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

"""Trajectory implementation using Agent Trajectory Interchange Format (ATIF).

For more details on the ATIF specification, see:
https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable, Collection, Iterable, Mapping, MutableMapping, Sequence, Set
import copy
import dataclasses
import datetime
import enum
import functools
import logging
import math
import sys
import types
from typing import Annotated, Any, ClassVar, Final, Generic, Literal, Self, TypeVar, TypedDict, Union, cast, get_args, get_origin
import weakref

import numpy as np
import pydantic

# ==============================================================================
# --- Pure ATIF Base Classes ---
# ==============================================================================


class Source(enum.StrEnum):
  """Source of the step message."""

  SYSTEM = enum.auto()
  USER = enum.auto()
  AGENT = enum.auto()


# Sequences whose elements all have one of these exact types are copied without
# per-element recursion: one C-level scan of `map(type, ...)` vets the whole
# sequence. Any other element type, including subclasses such as `StrEnum` and
# NumPy scalars, takes the recursive path, which also returns it unchanged.
_NON_FLOAT_SCALAR_TYPES: Final[frozenset[type[object]]] = frozenset(
    {bool, int, str, type(None)}
)
_JSON_SCALAR_TYPES: Final[frozenset[type[object]]] = _NON_FLOAT_SCALAR_TYPES | {
    float
}


class _PackedExtensionsDict(dict[str, Any]):
  """A dict of already-converted subclass fields packed under `extra`.

  Marks `extra[EXTENSIONS_KEY]` payloads so `_to_json_compatible` skips
  non-finite float sanitization on typed subclass fields even when a packed
  entry contains nested lists.
  """

  __slots__ = ()


class _JsonCompatibleDict(_PackedExtensionsDict):
  """A dict whose values `_pack_subclass_values_into_extra` already converted.

  Projecting a subclass model to base ATIF stores its serialized extension
  fields under `extra[EXTENSIONS_KEY]` in this type when every value is
  JSON-compatible and every `list` stored directly in it is a flat list of JSON
  scalars (token IDs, masks, logprobs, policy versions). `_to_json_compatible`
  and `_deep_copy_into_memo` therefore copy those lists with one C-level
  `list.copy()` instead of scanning every element again on each `model_dump()`
  or `deep_copy()`.

  Only `_pack_subclass_values_into_extra` creates instances; if any packed list
  holds nested containers, it stores a `_PackedExtensionsDict` instead. A plain
  `dict` with the same keys that a caller builds by hand also takes the regular
  conversion path, so unconverted arrays or tuples in it are still serialized
  correctly.
  """

  __slots__ = ()


def _copy_json_compatible_dict(value: _JsonCompatibleDict) -> dict[str, Any]:
  """Copies a pre-converted extension dict and its flat scalar lists."""
  out: dict[str, Any] = {}
  for key, element in value.items():
    element_type = type(element)
    if element_type is list:
      out[key] = element.copy()
    elif element_type in _JSON_SCALAR_TYPES:
      out[key] = element
    else:
      out[key] = _to_json_compatible(element)
  return out


def _to_json_compatible(
    value: Any, *, sanitize_nonfinite_floats: bool = False
) -> Any:
  """Recursively converts NumPy arrays and tuples nested in `value` to lists.

  Every `list` and `dict` in the result is a new object, so the output of
  `model_dump()` never shares a container with the model's `extra`.

  Args:
    value: The value to convert.
    sanitize_nonfinite_floats: If True, replaces non-finite floats in plain
      dicts, lists, and float/object ndarrays with None while keeping packed
      `_PackedExtensionsDict` extension payloads untouched.

  Returns:
    The JSON-compatible equivalent of `value`.
  """
  value_type = type(value)
  if isinstance(value, np.ndarray):
    as_list = value.tolist()
    if sanitize_nonfinite_floats and value.dtype.kind in ("f", "O"):
      return _to_json_compatible(as_list, sanitize_nonfinite_floats=True)
    return as_list
  if value_type is _JsonCompatibleDict:
    return _copy_json_compatible_dict(value)
  if value_type is _PackedExtensionsDict:
    return {k: _to_json_compatible(v) for k, v in value.items()}
  if sanitize_nonfinite_floats and isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, dict):
    return {
        k: _to_json_compatible(
            v, sanitize_nonfinite_floats=sanitize_nonfinite_floats
        )
        for k, v in value.items()
    }
  if isinstance(value, (list, tuple)):
    # Caller-supplied token or ID lists in `extra` are common; vet scalar-only
    # sequences with one C-level scan and copy them without a Python call per
    # element.
    fast_types = (
        _NON_FLOAT_SCALAR_TYPES
        if sanitize_nonfinite_floats
        else _JSON_SCALAR_TYPES
    )
    if fast_types.issuperset(map(type, value)):
      return list(value)
    return [
        _to_json_compatible(
            v, sanitize_nonfinite_floats=sanitize_nonfinite_floats
        )
        for v in value
    ]
  return value


def _serialize_dict(value: dict[str, Any] | None) -> dict[str, Any] | None:
  """Recursively converts nested NumPy arrays to lists and non-finite floats to None."""
  if value is None:
    return None
  return _to_json_compatible(value, sanitize_nonfinite_floats=True)


# Marks a key missing from a `dict.get` lookup.
_MISSING: Final[object] = object()


def _copy_scalar_list(value: list[Any], memo: dict[int, Any]) -> list[Any]:
  """Copies a list known to hold only JSON scalars, recording it in `memo`."""
  memoized_copy = memo.get(id(value), _MISSING)
  if memoized_copy is not _MISSING:
    return memoized_copy
  list_copy = value.copy()
  memo[id(value)] = list_copy
  return list_copy


def _is_json_scalar_annotation(annotation: Any) -> bool:
  """Returns whether `annotation` only admits `_JSON_SCALAR_TYPES` values."""
  if get_origin(annotation) is Annotated:
    annotation = get_args(annotation)[0]
  if annotation in _JSON_SCALAR_TYPES:
    return True
  if get_origin(annotation) in (types.UnionType, Union):
    return all(
        _is_json_scalar_annotation(member) for member in get_args(annotation)
    )
  return False


def _is_scalar_list_annotation(annotation: Any) -> bool:
  """Returns whether `annotation` only admits `list` values of JSON scalars.

  Matches `list[T]` (and unions of `list[T]` with non-list types such as `None`
  or `np.ndarray`, like `IntArray` and `FloatArray`) where `T` only admits
  `_JSON_SCALAR_TYPES` elements. Nested lists such as `list[list[list[int]]]`
  and model or dict lists return `False`.

  Args:
    annotation: A resolved field annotation from `model_fields`.

  Returns:
    `True` if any `list` value validated by the field is a flat list of JSON
    scalars.
  """
  if get_origin(annotation) is Annotated:
    annotation = get_args(annotation)[0]
  origin = get_origin(annotation)
  members = (
      get_args(annotation)
      if origin in (types.UnionType, Union)
      else (annotation,)
  )
  has_scalar_list = False
  for member in members:
    if get_origin(member) is Annotated:
      member = get_args(member)[0]
    if get_origin(member) is list:
      args = get_args(member)
      if len(args) != 1 or not _is_json_scalar_annotation(args[0]):
        return False
      has_scalar_list = True
    elif member is not np.ndarray and not _is_json_scalar_annotation(member):
      return False
  return has_scalar_list


def _scalar_list_fields(
    model_cls: type[pydantic.BaseModel],
) -> frozenset[str]:
  """Returns the names of fields on `model_cls` annotated as flat scalar lists."""
  return frozenset(
      name
      for name, field in model_cls.model_fields.items()
      if _is_scalar_list_annotation(field.annotation)
  )


def _deep_copy_model_dict(
    model: pydantic.BaseModel, memo: dict[int, Any]
) -> dict[str, Any]:
  """Deep-copies `model.__dict__` into `memo`.

  Fields that the model class lists in `SCALAR_LIST_FIELDS` hold flat lists of
  JSON scalars once validated (token IDs, masks, logprobs, policy versions), so
  a `list` in such a field is copied with one C-level `list.copy()` instead of
  a per-element type scan. Every other value takes `_deep_copy_into_memo`.

  Args:
    model: The model whose `__dict__` to copy.
    memo: The `copy.deepcopy` memo, mapping the `id()` of each copied original
      to its copy.

  Returns:
    A deep copy of `model.__dict__`.
  """
  model_dict = model.__dict__
  memoized_copy = memo.get(id(model_dict), _MISSING)
  if memoized_copy is not _MISSING:
    return memoized_copy
  scalar_list_fields = (
      type(model).SCALAR_LIST_FIELDS
      if isinstance(model, (Metrics, Step, TrajectoryMetadata))
      else frozenset()
  )
  dict_copy: dict[str, Any] = {}
  memo[id(model_dict)] = dict_copy
  for key, element in model_dict.items():
    element_type = type(element)
    if element_type is list and key in scalar_list_fields:
      element = _copy_scalar_list(element, memo)
    elif element_type not in _JSON_SCALAR_TYPES:
      element = _deep_copy_into_memo(element, memo)
    dict_copy[key] = element
  return dict_copy


def _deep_copy_into_memo(value: Any, memo: dict[int, Any]) -> Any:
  """Returns a deep copy of `value`, sharing `memo` with `copy.deepcopy`.

  `copy.deepcopy` makes a Python call per element of a list or dict, which
  dominates the cost of copying long token ID and logprob lists and nested
  JSON-like dicts such as tool definitions. This function copies exact `list`s,
  `dict`s, `_JsonCompatibleDict`s, and NumPy arrays without object elements
  itself: it reuses elements of `_JSON_SCALAR_TYPES`, which are immutable,
  without a call, copies a list holding only such elements with one C-level
  `list.copy()`, and copies an array with one `ndarray.copy()`. Like
  `copy.deepcopy`, it records each copy in `memo` before copying the values
  nested in it, so shared and cyclic references are copied once. Any other
  value goes to `copy.deepcopy` with the same `memo`. For a pydantic model, it
  copies `__dict__` via `_deep_copy_model_dict` and then calls the model's
  `__deepcopy__`, which finds that copy in `memo`.

  Args:
    value: The value to copy.
    memo: The `copy.deepcopy` memo, mapping the `id()` of each copied original
      to its copy.

  Returns:
    A deep copy of `value`.
  """
  value_type = type(value)
  if value_type in _JSON_SCALAR_TYPES:
    return value
  memoized_copy = memo.get(id(value), _MISSING)
  if memoized_copy is not _MISSING:
    return memoized_copy
  if value_type is np.ndarray and not value.dtype.hasobject:
    # Same buffer copy `ndarray.__deepcopy__` makes for these dtypes, without
    # the `copy.deepcopy` dispatch. Arrays holding Python objects, including
    # structured dtypes with an object field, must deep-copy their elements.
    array_copy = value.copy()
    memo[id(value)] = array_copy
    return array_copy
  if value_type is _JsonCompatibleDict:
    packed_copy = _JsonCompatibleDict()
    memo[id(value)] = packed_copy
    for key, element in value.items():
      element_type = type(element)
      if element_type is list:
        # Flat scalar lists by construction; see `_JsonCompatibleDict`.
        element = _copy_scalar_list(element, memo)
      elif element_type not in _JSON_SCALAR_TYPES:
        element = _deep_copy_into_memo(element, memo)
      packed_copy[key] = element
    return packed_copy
  # Subclasses of `list` and `dict` are left to `copy.deepcopy`, which
  # preserves their type.
  if value_type is list:
    if _JSON_SCALAR_TYPES.issuperset(map(type, value)):
      scalar_list_copy = value.copy()
      memo[id(value)] = scalar_list_copy
      return scalar_list_copy
    list_copy: list[Any] = []
    memo[id(value)] = list_copy
    for element in value:
      if type(element) not in _JSON_SCALAR_TYPES:
        element = _deep_copy_into_memo(element, memo)
      list_copy.append(element)
    return list_copy
  if value_type is dict:
    dict_copy: dict[Any, Any] = {}
    memo[id(value)] = dict_copy
    for key, element in value.items():
      # Copies the value before the key, in the order `copy.deepcopy` does.
      if type(element) not in _JSON_SCALAR_TYPES:
        element = _deep_copy_into_memo(element, memo)
      if type(key) not in _JSON_SCALAR_TYPES:
        key = _deep_copy_into_memo(key, memo)
      dict_copy[key] = element
    return dict_copy
  if isinstance(value, pydantic.BaseModel):
    # Copied here first, so that `__deepcopy__` finds this copy in `memo`.
    _deep_copy_model_dict(value, memo)
    # Calls `__deepcopy__` itself, as `copy.deepcopy(value, memo)` does on a
    # memo miss. If a field refers back to `value`, copying `__dict__` has
    # already put an inner copy of `value` in `memo`, which `copy.deepcopy`
    # would return instead of making the outer copy.
    copied_model = value.__deepcopy__(memo)
    memo[id(value)] = copied_model
    return copied_model
  return copy.deepcopy(value, memo)


_ModelT = TypeVar("_ModelT", bound=pydantic.BaseModel)


def deep_copy(model: _ModelT) -> _ModelT:
  """Returns a deep copy of `model`, copying plain lists and dicts faster.

  The copy matches `copy.deepcopy(model)` in types, values, and the sharing of
  nested objects, so for models without extra attributes or mutable private
  attributes, such as all models in this module, it also matches
  `model.model_copy(deep=True)`. See `_deep_copy_into_memo` for how the copy is
  made faster.

  Args:
    model: The model to copy.

  Returns:
    A copy of `model` that shares no mutable state with it.
  """
  return _deep_copy_into_memo(model, memo={})


_EXTRA_FIELD: Final[str] = "extra"

# Subclass fields promoted onto TrajectoryMetadata whose legacy packed entries
# inside `extra[EXTENSIONS_KEY]` remain valid for backward compatibility when
# the top-level canonical field is unset.
_PROMOTED_METADATA_EXTENSION_FIELDS: Final[frozenset[str]] = frozenset(
    {"status", "total_reward"}
)


@functools.lru_cache(maxsize=None)
def _get_field_names(model_cls: type[pydantic.BaseModel]) -> set[str]:
  """Returns the cached set of field names for `model_cls`."""
  return set(model_cls.model_fields)


@functools.lru_cache(maxsize=None)
def _get_field_serializers(
    model_cls: type[pydantic.BaseModel],
) -> Mapping[str, Callable[..., Any]]:
  """Returns cached custom PlainSerializer functions keyed by field name."""
  serializers: dict[str, Callable[..., Any]] = {}
  for name, field_info in model_cls.model_fields.items():
    for meta in field_info.metadata:
      if isinstance(meta, pydantic.PlainSerializer):
        serializers[name] = meta.func
  return serializers


def _get_non_none_fields(
    model: pydantic.BaseModel,
    field_names: set[str],
) -> dict[str, Any]:
  """Returns non-None field values read directly from `model`."""
  values_by_field = {}
  for field in field_names:
    value = getattr(model, field)
    if value is not None:
      values_by_field[field] = value
  return values_by_field


def _is_flat_scalar_source(
    raw: Any, field: str, scalar_list_fields: frozenset[str]
) -> bool:
  """Returns whether packing `raw` yields a flat list of JSON scalars."""
  if isinstance(raw, np.ndarray):
    return raw.ndim == 1 and raw.dtype.kind in "biuf"
  return isinstance(raw, list) and field in scalar_list_fields


def _pack_subclass_values_into_extra(
    subclass_model: Step | TrajectoryMetadata,
    base_atif_cls: type[pydantic.BaseModel],
    exclude_field_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
  """Packs subclass-specific fields into `extra[subclass_model.EXTENSIONS_KEY]`.

  Args:
    subclass_model: The `Step` or `TrajectoryMetadata` instance being projected
      down to its base ATIF model.
    base_atif_cls: The target base ATIF model class (`Step` or
      `TrajectoryMetadata`).
    exclude_field_names: Subclass fields to omit rather than pack into `extra`
      (e.g. `steps` and `subagent_trajectories` when projecting a `Trajectory`
      to `TrajectoryMetadata`).

  Returns:
    A field-value dict ready for `base_atif_cls.model_validate(...)`, or `None`
    if `subclass_model` defines no fields beyond `base_atif_cls`.
  """
  source_field_names = _get_field_names(type(subclass_model))
  base_field_names = _get_field_names(base_atif_cls)
  if source_field_names == base_field_names:
    return None

  subclass_field_names = (
      source_field_names - base_field_names - exclude_field_names
  )
  base_values_by_field = _get_non_none_fields(
      subclass_model, base_field_names - {_EXTRA_FIELD}
  )

  # Convert subclass extension fields directly without invoking `model_dump`,
  # which would re-traverse serialized array lists to validate `return_type`.
  field_serializers = _get_field_serializers(type(subclass_model))
  subclass_fields = {
      field: getattr(subclass_model, field) for field in subclass_field_names
  }
  subclass_values_by_field = {
      field: (
          field_serializers[field](value)
          if field in field_serializers
          else _to_json_compatible(value)
      )
      for field, value in subclass_fields.items()
  }

  extra = dict(subclass_model.extra or {})
  if subclass_values_by_field:
    extensions_key = subclass_model.EXTENSIONS_KEY
    # Caller-supplied extensions are converted here so that everything stored
    # in the packed dict is JSON-compatible. `_JsonCompatibleDict` marks flat
    # scalar-list payloads for C-level list copying; `_PackedExtensionsDict`
    # preserves typed subclass floats when any packed list is nested.
    existing_extensions = _to_json_compatible(
        extra.get(extensions_key) or {}, sanitize_nonfinite_floats=True
    )
    packed = existing_extensions | subclass_values_by_field
    scalar_list_fields = type(subclass_model).SCALAR_LIST_FIELDS
    is_flat = all(
        not isinstance(value, list)
        or _is_flat_scalar_source(
            subclass_fields.get(key), key, scalar_list_fields
        )
        or _JSON_SCALAR_TYPES.issuperset(map(type, value))
        for key, value in packed.items()
    )
    packed_dict_cls = (
        _JsonCompatibleDict if is_flat else _PackedExtensionsDict
    )
    extra[extensions_key] = packed_dict_cls(packed)
  if extra:
    base_values_by_field[_EXTRA_FIELD] = extra
  return base_values_by_field


def _unpack_subclass_values_from_extra(
    atif_model: Step | TrajectoryMetadata,
    subclass_cls: type[Step | TrajectoryMetadata],
) -> dict[str, Any]:
  """Extracts `atif_model.extra[subclass_cls.EXTENSIONS_KEY]` into top-level fields.

  Args:
    atif_model: The base ATIF `Step` or `TrajectoryMetadata` instance holding
      packed extension fields in `extra`.
    subclass_cls: The concrete `Step` or `TrajectoryMetadata` subclass to
      rehydrate into.

  Returns:
    A field-value dict ready for `subclass_cls.model_validate(...)`.
  """
  extensions_key = getattr(subclass_cls, "EXTENSIONS_KEY", None)
  extra = dict(atif_model.extra or {})
  packed_extensions = (
      dict(extra.pop(extensions_key, None) or {}) if extensions_key else {}
  )

  subclass_all_fields = _get_field_names(subclass_cls)
  base_field_names = _get_field_names(type(atif_model))
  extension_field_names = subclass_all_fields - base_field_names

  values_by_field = _get_non_none_fields(
      atif_model, (base_field_names & subclass_all_fields) - {_EXTRA_FIELD}
  )

  # Promote fields declared on `subclass_cls` (plus legacy promoted metadata
  # fields when unset at the top level), leaving unrecognized keys in `extra`.
  promoted_fallbacks = (
      _PROMOTED_METADATA_EXTENSION_FIELDS - values_by_field.keys()
      if isinstance(atif_model, TrajectoryMetadata)
      else frozenset()
  )
  for field in packed_extensions.keys() & (
      extension_field_names | promoted_fallbacks
  ):
    values_by_field[field] = packed_extensions.pop(field)
  if packed_extensions and extensions_key:
    extra[extensions_key] = packed_extensions
  if extra:
    values_by_field[_EXTRA_FIELD] = extra
  return values_by_field


_ARRAY_BLOB_KEYS: Final[frozenset[str]] = frozenset({"shape", "dtype", "data"})

IntArrayDtype = Literal[
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
]
_INT_DTYPE_BY_NAME: Final[Mapping[str, np.dtype[Any]]] = {
    name: np.dtype(name).newbyteorder("<") for name in get_args(IntArrayDtype)
}
_DEFAULT_INT_DTYPE: Final[np.dtype[np.int64]] = np.dtype("<i8")

FloatArrayDtype = Literal["float16", "float32", "float64"]
_FLOAT_DTYPE_BY_NAME: Final[Mapping[str, np.dtype[Any]]] = {
    name: np.dtype(name).newbyteorder("<") for name in get_args(FloatArrayDtype)
}
_DEFAULT_FLOAT_DTYPE: Final[np.dtype[np.float64]] = np.dtype("<f8")

_NUMERIC_DTYPE_NAMES: Final[frozenset[str]] = frozenset(
    _INT_DTYPE_BY_NAME
) | frozenset(_FLOAT_DTYPE_BY_NAME)


def encode_base64_array(arr: np.ndarray) -> dict[str, Any]:
  """Encodes a C-contiguous little-endian numeric array into a base64 dict.

  Args:
    arr: NumPy array to encode. Must use a supported numeric dtype (8- to 64-bit
      signed or unsigned integer, or float16/float32/float64), be C-contiguous,
      and use little-endian byte order.

  Returns:
    Dict with `shape`, `dtype`, and base64-encoded ASCII `data` (`""` when `arr`
    is empty).

  Raises:
    ValueError: If `arr` uses an unsupported dtype, is not C-contiguous, or is
      not little-endian.
  """
  if arr.dtype.name not in _NUMERIC_DTYPE_NAMES:
    raise ValueError(
        f"Unsupported array dtype {arr.dtype.name!r}; expected"
        f" {sorted(_NUMERIC_DTYPE_NAMES)}."
    )
  if not arr.flags.c_contiguous or arr.dtype != arr.dtype.newbyteorder("<"):
    raise ValueError(
        "Expected a C-contiguous little-endian array, got"
        f" dtype={arr.dtype}, c_contiguous={arr.flags.c_contiguous}."
    )
  if arr.size == 0:
    data = ""
  else:
    data = base64.b64encode(arr.data).decode("ascii")
  return {
      "shape": list(arr.shape),
      "dtype": arr.dtype.name,
      "data": data,
  }


def decode_base64_array(
    value: Mapping[str, Any],
    *,
    type_label: str,
    dtype_by_name: Mapping[str, np.dtype[Any]],
    validate_shape: Callable[[tuple[int, ...], str], None],
) -> np.ndarray:
  """Validates and decodes a serialized base64 array blob dict.

  Args:
    value: Mapping containing `shape`, `dtype`, and base64 `data` keys.
    type_label: Label included in `ValueError` messages on invalid payloads.
    dtype_by_name: Allowed dtype name to NumPy dtype mapping.
    validate_shape: Callback raising `ValueError` if `(shape, dtype_name)` is
      invalid.

  Returns:
    A NumPy array in native byte order.

  Raises:
    ValueError: If keys, dtype, shape, base64 encoding, or byte length fail
      validation.
  """
  if set(value.keys()) != _ARRAY_BLOB_KEYS:
    raise ValueError(
        f"Invalid serialized {type_label} keys {sorted(value.keys())};"
        f" expected {sorted(_ARRAY_BLOB_KEYS)}."
    )
  dtype_name = value["dtype"]
  if not isinstance(dtype_name, str) or dtype_name not in dtype_by_name:
    raise ValueError(
        f"Unsupported {type_label} dtype {dtype_name!r}; expected"
        f" {sorted(dtype_by_name)}."
    )
  dtype = dtype_by_name[dtype_name]
  raw_shape = value["shape"]
  if not isinstance(raw_shape, (list, tuple)) or not all(
      isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
      for dim in raw_shape
  ):
    raise ValueError(
        f"Invalid {type_label} shape {raw_shape!r}; expected non-negative"
        " integer dimensions."
    )
  shape = tuple(int(dim) for dim in raw_shape)
  validate_shape(shape, dtype_name)
  encoded = value["data"]
  if not isinstance(encoded, str):
    raise ValueError(
        f"Expected base64 string for {type_label} data, got"
        f" {type(encoded).__name__}."
    )
  try:
    raw_bytes = base64.b64decode(encoded.encode("ascii"), validate=True)
  except (UnicodeEncodeError, binascii.Error) as exc:
    raise ValueError(f"Failed to decode {type_label} blob: {exc}") from exc
  expected_bytes = math.prod(shape) * dtype.itemsize
  if len(raw_bytes) != expected_bytes:
    raise ValueError(
        f"Decoded {type_label} byte length {len(raw_bytes)} does not match"
        f" shape {shape} * {dtype.itemsize} ({expected_bytes} bytes)."
    )
  arr = np.frombuffer(raw_bytes, dtype=dtype)
  if len(shape) > 1:
    arr = arr.reshape(shape)
  return arr.astype(dtype.newbyteorder("="), copy=True)


@dataclasses.dataclass(frozen=True, slots=True)
class _Array1DCodec:
  """Validation and base64 serialization codec for a 1D typed array field."""

  label: str
  dtype_by_name: Mapping[str, np.dtype[Any]]
  default_dtype: np.dtype[Any]
  exact_scalar_types: frozenset[type[object]]
  allowed_ndarray_dtypes: Set[str]

  def _validate_blob_shape(
      self, shape: tuple[int, ...], dtype_name: str
  ) -> None:
    """Enforces 1D rank on decoded base64 blob shapes."""
    del dtype_name  # Unused for 1D arrays.
    if len(shape) != 1:
      raise ValueError(
          f"Invalid {self.label} shape {list(shape)!r}; expected 1"
          " non-negative integer."
      )

  def _validate_ndarray(self, value: np.ndarray) -> np.ndarray:
    """Validates 1D shape and numeric dtype, normalizing empty arrays."""
    if value.ndim != 1:
      raise ValueError(
          f"Expected a 1D array for {self.label}, got shape {value.shape}."
      )
    if value.dtype.name in self.allowed_ndarray_dtypes:
      return value
    if value.size == 0 and value.dtype.name in _NUMERIC_DTYPE_NAMES:
      return np.empty(0, dtype=self.default_dtype)
    raise ValueError(
        f"Unsupported {self.label} dtype {value.dtype.name!r}; expected"
        f" {sorted(self.allowed_ndarray_dtypes)}."
    )

  def validate(
      self,
      value: Any,
      handler: pydantic.ValidatorFunctionWrapHandler,
  ) -> np.ndarray | list[Any] | None:
    """Fast-paths None, 1D np.ndarray, base64 blobs, and exact scalar lists."""
    if value is None:
      return None
    if isinstance(value, np.ndarray):
      return self._validate_ndarray(value)
    if isinstance(value, Mapping):
      return decode_base64_array(
          value,
          type_label=self.label,
          dtype_by_name=self.dtype_by_name,
          validate_shape=self._validate_blob_shape,
      )
    if isinstance(value, list) and self.exact_scalar_types.issuperset(
        map(type, value)
    ):
      return list(value)
    return handler(value)

  def serialize(
      self,
      value: np.ndarray | Sequence[Any] | None,
  ) -> dict[str, Any] | None:
    """Serializes a 1D array or sequence into a base64 binary blob dict."""
    if value is None:
      return None
    if isinstance(value, np.ndarray):
      arr = self._validate_ndarray(value)
    else:
      if isinstance(value, (Mapping, str, bytes)):
        raise ValueError(
            f"Unsupported type for {self.label}: {type(value).__name__}."
        )
      arr = self._validate_ndarray(np.asarray(value))
    target_dtype = self.dtype_by_name.get(arr.dtype.name, self.default_dtype)
    if arr.dtype == target_dtype and arr.flags.c_contiguous:
      contig = arr
    else:
      contig = np.ascontiguousarray(arr, dtype=target_dtype)
    return encode_base64_array(contig)


_INT_1D_CODEC: Final[_Array1DCodec] = _Array1DCodec(
    label="IntArray",
    dtype_by_name=_INT_DTYPE_BY_NAME,
    default_dtype=_DEFAULT_INT_DTYPE,
    exact_scalar_types=frozenset({int}),
    allowed_ndarray_dtypes=frozenset(_INT_DTYPE_BY_NAME),
)

_FLOAT_1D_CODEC: Final[_Array1DCodec] = _Array1DCodec(
    label="FloatArray",
    dtype_by_name=_FLOAT_DTYPE_BY_NAME,
    default_dtype=_DEFAULT_FLOAT_DTYPE,
    exact_scalar_types=frozenset({float}),
    allowed_ndarray_dtypes=_NUMERIC_DTYPE_NAMES,
)


class SerializedIntArray(TypedDict):
  """Compact JSON-serializable Base64 envelope for a 1D integer array."""

  shape: list[int]
  dtype: IntArrayDtype
  data: str


# `np.ndarray` comes first in these unions, and `_Array1DCodec.validate`
# fast-paths `None`, `np.ndarray`, serialized Base64 dicts, and exact
# `list[int]` / `list[float]` inputs with one C-level scan.
IntArray = Annotated[
    np.ndarray | list[int] | None,
    pydantic.WrapValidator(_INT_1D_CODEC.validate),
    pydantic.PlainSerializer(
        _INT_1D_CODEC.serialize,
        return_type=SerializedIntArray | None,
        when_used="always",
    ),
]


class SerializedFloatArray(TypedDict):
  """Compact JSON-serializable Base64 envelope for a 1D float array."""

  shape: list[int]
  dtype: FloatArrayDtype
  data: str


FloatArray = Annotated[
    np.ndarray | list[float] | None,
    pydantic.WrapValidator(_FLOAT_1D_CODEC.validate),
    pydantic.PlainSerializer(
        _FLOAT_1D_CODEC.serialize,
        return_type=SerializedFloatArray | None,
        when_used="always",
    ),
]

MetadataDict = Annotated[
    dict[str, Any] | None,
    pydantic.PlainSerializer(
        _serialize_dict, return_type=dict[str, Any] | None, when_used="always"
    ),
]

ArgumentsDict = Annotated[
    dict[str, Any],
    pydantic.PlainSerializer(
        _serialize_dict, return_type=dict[str, Any], when_used="always"
    ),
]


class SubagentTrajectoryRef(pydantic.BaseModel):
  """Reference to a delegated subagent trajectory."""

  trajectory_id: str | None = pydantic.Field(
      default=None,
      description="ID of the subagent trajectory in parent.",
  )
  session_id: str | None = pydantic.Field(
      default=None,
      description="Run identity of the subagent, for debugging/correlation.",
  )
  trajectory_path: str | None = pydantic.Field(
      default=None,
      description="Path/URL of external subagent trajectory file.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom metadata about the subagent execution.",
  )

  @pydantic.model_validator(mode="after")
  def validate_is_resolvable(self) -> SubagentTrajectoryRef:
    if self.trajectory_id is None and self.trajectory_path is None:
      raise ValueError(
          "SubagentTrajectoryRef must set either trajectory_id or"
          " trajectory_path."
      )
    return self


class ObservationResult(pydantic.BaseModel):
  """A single result within an observation."""

  source_call_id: str | None = pydantic.Field(
      default=None,
      description="The corresponding tool_call_id from the step's tool_calls.",
  )
  content: str | None = pydantic.Field(
      default=None,
      description="Output or result from the action/tool execution.",
  )
  subagent_trajectory_ref: list[SubagentTrajectoryRef] | None = pydantic.Field(
      default=None,
      description="References to delegated subagent trajectories.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom observation result metadata.",
  )


class Observation(pydantic.BaseModel):
  """Environment feedback/result after actions or system events."""

  results: list[ObservationResult] = pydantic.Field(
      default_factory=list,
      description="Array of result objects from actions or tool calls.",
  )


class Metrics(pydantic.BaseModel):
  """LLM operational and confidence data for a step."""

  model_config = pydantic.ConfigDict(ser_json_inf_nan="strings")

  # Fields whose `list` values hold only JSON scalars once validated, so
  # `deep_copy` copies them with one `list.copy()` instead of a per-element
  # scan. Populated from `model_fields` for `Metrics` and its subclasses.
  SCALAR_LIST_FIELDS: ClassVar[frozenset[str]] = frozenset()

  @classmethod
  def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
    super().__pydantic_init_subclass__(**kwargs)
    cls.SCALAR_LIST_FIELDS = _scalar_list_fields(cls)

  prompt_tokens: int | None = pydantic.Field(
      default=None,
      description="Total input tokens, including cached and non-cached.",
  )
  completion_tokens: int | None = pydantic.Field(
      default=None,
      description="Total generated output tokens.",
  )
  cached_tokens: int | None = pydantic.Field(
      default=None,
      description="Number of prompt tokens that hit the cache.",
  )
  cost_usd: float | None = pydantic.Field(
      default=None,
      description="Monetary cost of the model call in USD.",
  )
  prompt_token_ids: list[int] | None = pydantic.Field(
      default=None,
      description="Sequence of token IDs sent to the LLM.",
  )
  completion_token_ids: list[int] | None = pydantic.Field(
      default=None,
      description="Sequence of token IDs generated by the LLM.",
  )
  logprobs: list[float] | None = pydantic.Field(
      default=None,
      description="Log probability assigned to each generated token.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Other operational metrics.",
  )


Metrics.SCALAR_LIST_FIELDS = _scalar_list_fields(Metrics)


class FinalMetrics(pydantic.BaseModel):
  """Aggregate statistics for the entire trajectory."""

  model_config = pydantic.ConfigDict(ser_json_inf_nan="strings")

  total_prompt_tokens: int | None = pydantic.Field(
      default=None,
      description="Sum of all prompt tokens across all steps.",
  )
  total_completion_tokens: int | None = pydantic.Field(
      default=None,
      description="Sum of all completion tokens across all steps.",
  )
  total_cached_tokens: int | None = pydantic.Field(
      default=None,
      description="Sum of all cached tokens across all steps.",
  )
  total_cost_usd: float | None = pydantic.Field(
      default=None,
      description="Total monetary cost of the trajectory in USD.",
  )
  total_steps: int | None = pydantic.Field(
      default=None,
      description="Total step count in the trajectory.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom aggregate metrics.",
  )


class TrajectoryMetrics(pydantic.BaseModel):
  """Flexible metric capture expanding beyond `FinalMetrics`.

  Captures lightweight trajectory-level summaries, execution timings, RL
  training statistics, and other environment or computation metrics. Heavy
  per-token arrays belong on `Step`.
  """

  model_config = pydantic.ConfigDict(extra="forbid")

  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom metrics",
  )


class ToolCall(pydantic.BaseModel):
  """A tool call within a step."""

  tool_call_id: str = pydantic.Field(
      description="Unique identifier for the tool invocation.",
  )
  function_name: str = pydantic.Field(
      description="Name of the function or tool being called.",
  )
  arguments: ArgumentsDict = pydantic.Field(
      default_factory=dict,
      description="JSON-serializable arguments passed to the function.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom tool-call-level metadata.",
  )


_AgentOnlyField = Literal[
    "model_name",
    "reasoning_effort",
    "reasoning_content",
    "tool_calls",
    "metrics",
]
_AGENT_ONLY_FIELDS: Final[tuple[_AgentOnlyField, ...]] = get_args(
    _AgentOnlyField
)

_LlmOnlyField = Literal[
    "metrics",
    "reasoning_content",
    "model_name",
    "reasoning_effort",
]
_LLM_ONLY_FIELDS: Final[tuple[_LlmOnlyField, ...]] = get_args(_LlmOnlyField)


def _validate_subclass_extensions_key(cls: type[pydantic.BaseModel]) -> None:
  """Raises TypeError if `cls` does not define a non-empty EXTENSIONS_KEY."""
  extensions_key = getattr(cls, "EXTENSIONS_KEY", None)
  if not isinstance(extensions_key, str) or not extensions_key:
    raise TypeError(
        f"{cls.__name__} must define a non-empty string 'EXTENSIONS_KEY'"
        " ClassVar."
    )


class Step(pydantic.BaseModel):
  """A single turn/interaction step."""

  model_config = pydantic.ConfigDict(
      extra="forbid",
      ser_json_inf_nan="strings",
  )

  # Key in `extra` under which subclass-specific fields are packed when
  # projecting to base ATIF. Subclasses must define this ClassVar.
  EXTENSIONS_KEY: ClassVar[str]

  # Fields whose `list` values hold only JSON scalars once validated, so
  # `deep_copy` copies them with one `list.copy()` instead of a per-element
  # scan. Populated in `__pydantic_init_subclass__` from `model_fields`.
  SCALAR_LIST_FIELDS: ClassVar[frozenset[str]] = frozenset()

  # Heavy array fields that stores may be configured to drop before writing
  # (via `exclude_step_arrays`), e.g. for observability-only runs. Subclasses
  # declare their own fields; base ATIF steps define none.
  EXCLUDABLE_ARRAY_FIELDS: ClassVar[frozenset[str]] = frozenset()

  @classmethod
  def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
    """Validates `EXTENSIONS_KEY` and records scalar-list fields."""
    super().__pydantic_init_subclass__(**kwargs)
    _validate_subclass_extensions_key(cls)
    cls.SCALAR_LIST_FIELDS = _scalar_list_fields(cls)

  step_id: int = pydantic.Field(
      description="Ordinal index of the turn (starting from 1).",
  )
  timestamp: datetime.datetime | None = pydantic.Field(
      default=None,
      description="UTC timestamp indicating when the step occurred.",
  )
  source: Source = pydantic.Field(
      description="Originator of the step (system, user, or agent).",
  )
  model_name: str | None = pydantic.Field(
      default=None,
      description="The specific LLM model used for this turn.",
  )
  reasoning_effort: str | float | None = pydantic.Field(
      default=None,
      description="Qualitative or quantitative measure of effort.",
  )
  message: str = pydantic.Field(
      description="Dialogue message content.",
  )
  reasoning_content: str | None = pydantic.Field(
      default=None,
      description="Agent's explicit internal reasoning or thoughts.",
  )
  tool_calls: list[ToolCall] | None = pydantic.Field(
      default=None,
      description="Structured actions or tools invoked by the agent.",
  )
  observation: Observation | None = pydantic.Field(
      default=None,
      description="Environment feedback resulting from the step's actions.",
  )
  metrics: Metrics | None = pydantic.Field(
      default=None,
      description="LLM operational and confidence metrics for this step.",
  )
  is_copied_context: bool | None = pydantic.Field(
      default=None,
      description="True if step was copied from a previous run.",
  )
  llm_call_count: int | None = pydantic.Field(
      default=None,
      ge=0,
      description="Number of LLM inferences this step represents.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom step-level metadata.",
  )

  @pydantic.model_validator(mode="after")
  def validate_agent_only_fields(self) -> Step:
    """Validate that certain fields are only present for agent steps."""
    if self.source == Source.AGENT:
      return self
    for field in _AGENT_ONLY_FIELDS:
      if getattr(self, field) is not None:
        raise ValueError(
            f"Field '{field}' is only applicable when source is 'agent', "
            f"but source is '{self.source}'"
        )
    return self

  @pydantic.model_validator(mode="after")
  def validate_llm_call_count_zero_fields(self) -> Step:
    """Enforce ATIF v1.7 no-LLM orchestration rule."""
    if self.llm_call_count != 0 or self.source != Source.AGENT:
      return self
    for field in _LLM_ONLY_FIELDS:
      if getattr(self, field) is not None:
        raise ValueError(
            f"Field '{field}' must be absent when llm_call_count is 0 "
            "(deterministic dispatch on a 'source: agent' step)"
        )
    return self

  def without_excluded_fields(self, exclude: Set[str]) -> Self:
    """Returns this step with the `exclude` fields set to None.

    Uses a shallow `model_copy`, so this step is never mutated and the dropped
    values are never copied. Names this step's class does not define, or whose
    values are already None, are ignored. Callers are expected to pass names
    validated against `EXCLUDABLE_ARRAY_FIELDS`.

    Args:
      exclude: Names of fields to drop.

    Returns:
      A shallow copy with the fields dropped, or `self` if nothing was dropped.
    """
    if not exclude:
      return self
    fields = type(self).model_fields
    update = {
        field: None
        for field in exclude
        if field in fields and getattr(self, field) is not None
    }
    return self.model_copy(update=update) if update else self

  # TODO(tunix-dev): Add automatic Step subclass registration and resolution
  # (mirroring TrajectoryMetadata._SUBCLASS_FIELDS and resolve_subclass) so
  # persistent stores rehydrate custom Step subclasses automatically.
  def to_atif_step(self, step_id_offset: int = 0) -> Step:
    """Converts this step to a base ATIF Step, storing subclass fields in extra."""
    target_values_by_field = _pack_subclass_values_into_extra(self, Step)
    if target_values_by_field is None:
      return self
    target_values_by_field["step_id"] = self.step_id + step_id_offset
    return Step.model_validate(target_values_by_field)

  @classmethod
  def from_atif_step(cls, step: Step, step_id_offset: int = 0) -> Self:
    """Rehydrates a base ATIF Step into this step subclass.

    Args:
      step: Step returned as-is if already of `cls`, or unpacked from `extra`.
      step_id_offset: Offset subtracted from `step.step_id` when converting to
        the subclass numbering scheme.

    Returns:
      An instance of `cls`.

    Raises:
      ValueError: If `step.step_id` is smaller than `step_id_offset`.
    """
    if isinstance(step, cls):
      return step
    if step.step_id < step_id_offset:
      raise ValueError(
          f"Expected a {step_id_offset}-indexed ATIF step_id, got"
          f" {step.step_id}. It may already use {cls.__name__}'s numbering."
      )
    target_values_by_field = _unpack_subclass_values_from_extra(step, cls)
    target_values_by_field["step_id"] = step.step_id - step_id_offset
    return cls.model_validate(target_values_by_field)


def validate_step_array_exclusions(
    fields: Collection[str],
    allowed_fields: Set[str] | None = None,
) -> frozenset[str]:
  """Validates and normalizes a collection of step array fields to exclude.

  The check is schema-agnostic: callers that know the step schema pass its
  excludable fields (e.g. `TrajectoryMetadata.excludable_step_array_fields()`)
  as `allowed_fields`.

  Args:
    fields: Names of step array fields to drop before queueing writes.
    allowed_fields: If given, every name in `fields` must be in this set.

  Returns:
    The validated field names as a frozenset.

  Raises:
    TypeError: If `fields` is not a collection, is a string, bytes, or mapping
      (e.g. `{"logprobs": False}`), or contains non-string entries.
    ValueError: If `allowed_fields` is given and `fields` contains names
      outside it.
  """
  if isinstance(fields, (str, bytes, Mapping)) or not isinstance(
      fields, Collection
  ):
    raise TypeError(
        "exclude_step_arrays must be a collection of field names (e.g. a"
        f" list), not a string, bytes, or mapping; got {fields!r}."
    )
  excluded = frozenset(fields)
  non_str = [field for field in excluded if not isinstance(field, str)]
  if non_str:
    raise TypeError(
        "exclude_step_arrays must contain only field name strings; got"
        f" {non_str!r}."
    )
  if allowed_fields is not None:
    unknown = excluded - allowed_fields
    if unknown:
      raise ValueError(
          f"Unsupported exclude_step_arrays fields {sorted(unknown)}; supported"
          f" fields are {sorted(allowed_fields)}."
      )
  return excluded


class Agent(pydantic.BaseModel):
  """Basic agent metadata."""

  name: str = pydantic.Field(
      description="Name of the agent system.",
  )
  version: str = pydantic.Field(
      description="Version of the agent system.",
  )
  model_name: str | None = pydantic.Field(
      default=None,
      description="Default LLM model used for this trajectory.",
  )
  tool_definitions: list[dict[str, Any]] | None = pydantic.Field(
      default=None,
      description="Array of tool definitions available to the agent.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom agent configuration details.",
  )


def _rehydrate_sequence(
    items: Sequence[Any],
    rehydrator: Callable[[Any], Any] | None,
) -> list[Any]:
  """Copies `items` into a list, applying `rehydrator` when provided."""
  if rehydrator is None:
    return list(items)
  return [rehydrator(item) for item in items]


class TrajectoryMetadata(pydantic.BaseModel):
  """Metadata for a trajectory (excluding steps and subagents)."""

  model_config = pydantic.ConfigDict(
      extra="forbid",
      ser_json_inf_nan="strings",
  )

  # Key in `extra` under which subclass-specific fields are packed when
  # projecting to base ATIF. Subclasses must define this ClassVar.
  EXTENSIONS_KEY: ClassVar[str]

  # Fields whose `list` values hold only JSON scalars once validated, so
  # `deep_copy` copies them with one `list.copy()` instead of a per-element
  # scan. Populated in `__pydantic_init_subclass__` from `model_fields`.
  SCALAR_LIST_FIELDS: ClassVar[frozenset[str]] = frozenset()

  # Step classes written to trajectories with this metadata type. Used to
  # validate a store's `exclude_step_arrays` against the bound step schema.
  STEP_CLASSES: ClassVar[tuple[type[Step], ...]] = (Step,)

  # Maps each registered TrajectoryMetadata subclass to the set of extension
  # field names it defines beyond the base ATIF TrajectoryMetadata schema.
  # WeakKeyDictionary avoids keeping dynamically defined/test classes alive.
  _SUBCLASS_FIELDS: ClassVar[
      MutableMapping[type[TrajectoryMetadata], frozenset[str]]
  ] = weakref.WeakKeyDictionary()

  # Maps each registered TrajectoryMetadata subclass to its paired Trajectory
  # subclass. WeakKeyDictionary avoids keeping dynamically defined/test classes alive.
  _PAIRED_TRAJECTORY_CLASSES: ClassVar[
      MutableMapping[type[TrajectoryMetadata], type[Trajectory[Any]]]
  ] = weakref.WeakKeyDictionary()

  @classmethod
  def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
    """Validates `EXTENSIONS_KEY` and registers extension fields for subclasses.

    Unlike Python's standard `__init_subclass__` (which runs before Pydantic's
    metaclass builds `cls.model_fields`), `__pydantic_init_subclass__` is
    invoked by Pydantic after `cls.model_fields` is populated. We verify that
    `cls` defines a non-empty `EXTENSIONS_KEY` and record the set of fields that
    `cls` adds on top of base `TrajectoryMetadata` so `resolve_subclass` can
    match packed `extra[cls.EXTENSIONS_KEY]` keys back to the subclass that
    defined them.
    """
    super().__pydantic_init_subclass__(**kwargs)
    # `Trajectory` (defined later in this file) and its subclasses inherit from
    # `TrajectoryMetadata` to share root-level ATIF fields, but represent full
    # trajectories rather than standalone metadata classes.
    trajectory_base = globals().get("Trajectory")
    if cls.__name__ == "Trajectory":
      return
    if trajectory_base is not None and issubclass(cls, trajectory_base):
      for base in cls.__bases__:
        if (
            isinstance(base, type)
            and issubclass(base, TrajectoryMetadata)
            and base is not TrajectoryMetadata
            and not issubclass(base, trajectory_base)
        ):
          TrajectoryMetadata._PAIRED_TRAJECTORY_CLASSES[base] = cls
      return
    _validate_subclass_extensions_key(cls)
    cls.SCALAR_LIST_FIELDS = _scalar_list_fields(cls)
    extension_fields = frozenset(
        cls.model_fields.keys() - TrajectoryMetadata.model_fields.keys()
    )
    if extension_fields:
      cls._SUBCLASS_FIELDS[cls] = extension_fields

  schema_version: str = pydantic.Field(
      default="ATIF-v1.7",
      description="Compatibility version of the ATIF schema.",
  )
  session_id: str | None = pydantic.Field(
      default=None,
      description="Run-scoped identity sharing among segment files.",
  )
  trajectory_id: str | None = pydantic.Field(
      default=None,
      description="Canonical unique identifier for this trajectory document.",
  )
  agent: Agent = pydantic.Field(
      description="Metadata describing the execution agent.",
  )
  notes: str | None = pydantic.Field(
      default=None,
      description="Custom information, design notes, or explanations.",
  )
  final_metrics: FinalMetrics | None = pydantic.Field(
      default=None,
      description="Aggregate metrics for the entire run.",
  )
  continued_trajectory_ref: str | None = pydantic.Field(
      default=None,
      description="Reference to the continuation trajectory file.",
  )
  attempt: int = pydantic.Field(
      default=1,
      ge=1,
      description="1-based retry attempt counter for this trajectory.",
  )
  status: str | None = pydantic.Field(
      default=None,
      description=(
          "Execution outcome or lifecycle status of the trajectory, or None"
          " if not stated."
      ),
  )
  total_reward: float | None = pydantic.Field(
      default=None,
      description="Total cumulative reward, or None if unreported.",
  )
  extra: MetadataDict = pydantic.Field(
      default=None,
      description="Custom root-level metadata.",
  )

  @classmethod
  def excludable_step_array_fields(cls) -> frozenset[str]:
    """Returns the step array fields a store bound to `cls` may exclude."""
    return frozenset().union(
        *(step_cls.EXCLUDABLE_ARRAY_FIELDS for step_cls in cls.STEP_CLASSES)
    )

  @classmethod
  def step_ordinal(cls, step: Step) -> int:
    """Returns the 1-based ATIF step ordinal for `step` under this schema.

    Base ATIF `Step` instances are always 1-indexed. Subclass steps follow the
    paired `Trajectory` class's `STEP_ID_START` (`0` for 0-indexed subclasses,
    `1` for 1-indexed subclasses).
    """
    step_cls = type(step)
    if step_cls is Step:
      return step.step_id
    return step.step_id + (
        1 - cls._get_or_create_paired_trajectory_cls().STEP_ID_START
    )

  def get_prompt_id(self) -> str | None:
    """Returns this trajectory's prompt identifier, or None if not tracked.

    Subclasses that track prompt/task grouping override this method so store
    filtering (`exclude_prompt_ids`) remains decoupled from subclass schemas.
    """
    return None

  def _record_step_summary(self, step: Step) -> None:
    """Updates store-maintained summary fields after appending a new ordinal.

    Internal store lifecycle hook (currently invoked by
    `InMemoryTrajectoryStore.add_step` on new ordinals only; replacements call
    `_recompute_step_summaries`). Base ATIF metadata maintains no step-derived
    summary fields.

    Args:
      step: The newly persisted step instance.
    """
    del step

  def _recompute_step_summaries(self, steps: Iterable[Step]) -> None:
    """Resets and recomputes store-maintained summary fields from `steps`.

    Internal store lifecycle hook (currently invoked by
    `InMemoryTrajectoryStore.resume_attempt` and overwrite `add_step` only when
    overridden). Implementations must match resetting summary fields followed by
    `_record_step_summary` for each step in `steps`.

    Args:
      steps: All assembled steps belonging to the current attempt.
    """
    del steps

  def _preserve_store_derived_fields(
      self, existing: TrajectoryMetadata
  ) -> None:
    """Preserves store-maintained summary fields from `existing` onto `self`.

    Internal store lifecycle hook (currently invoked by
    `InMemoryTrajectoryStore.update_metadata` on the incoming copy only when an
    existing attempt record is already present).

    Args:
      existing: Previously stored metadata for the same attempt.
    """
    del existing

  def to_atif_metadata(self) -> TrajectoryMetadata:
    """Converts this metadata to base ATIF TrajectoryMetadata, storing subclass fields in extra."""
    exclude_field_names = (
        {"steps", "subagent_trajectories"}
        if isinstance(self, Trajectory)
        else frozenset()
    )
    target_values_by_field = _pack_subclass_values_into_extra(
        self,
        TrajectoryMetadata,
        exclude_field_names=exclude_field_names,
    )
    if target_values_by_field is None:
      return self
    return TrajectoryMetadata.model_validate(target_values_by_field)

  def get_extensions(self) -> dict[str, Any]:
    """Returns the packed subclass extensions dictionary from `extra`."""
    if not self.extra:
      return {}
    extensions_key = getattr(
        self.resolve_subclass(self), "EXTENSIONS_KEY", None
    )
    if not extensions_key:
      return {}
    packed_extensions = self.extra.get(extensions_key)
    return packed_extensions if isinstance(packed_extensions, dict) else {}

  @classmethod
  def resolve_subclass(
      cls, metadata: TrajectoryMetadata
  ) -> type[TrajectoryMetadata]:
    """Resolves the concrete TrajectoryMetadata class for `metadata`.

    When `metadata` is deserialized from storage as a base `TrajectoryMetadata`,
    subclass-specific fields for a registered subclass `subclass` are stored in
    `extra[subclass.EXTENSIONS_KEY]`. This method resolves the registered
    subclass in two tiers:
      1. Exact or subset match (`extension_keys <= subclass_fields`): covers
         normal persistence (`extension_keys == subclass_fields`) and forward
         schema evolution where new optional fields were added to the subclass.
         Picks the narrowest covering subclass, breaking ties in favor of `cls`
         when `resolve_subclass` is called on a specific subclass.
      2. Superset match (`subclass_fields <= extension_keys`): covers backward
         schema evolution where a deprecated field was removed from the subclass
         (or a caller placed custom keys in `extra[subclass.EXTENSIONS_KEY]`).
         Picks the widest subclass whose full field set is present, breaking
         ties in favor of `cls`; remaining unrecognized keys stay preserved in
         `extra[subclass.EXTENSIONS_KEY]`.
    Falls back to base `TrajectoryMetadata` when no extension keys are present
    or no registered subclass matches.

    Args:
      metadata: A `TrajectoryMetadata` instance (either already a concrete
        subclass or a base `TrajectoryMetadata` unpacked from ATIF).

    Returns:
      The resolved `TrajectoryMetadata` class.
    """
    metadata_cls = type(metadata)
    if not isinstance(metadata, Trajectory):
      if metadata_cls is not TrajectoryMetadata:
        return metadata_cls
    else:
      # `Trajectory` subclasses multiply inherit from `Trajectory` and their
      # paired `TrajectoryMetadata` subclass. Walk the Method Resolution Order
      # (`__mro__`) to find the paired metadata subclass.
      for base in metadata_cls.__mro__:
        if base in cls._SUBCLASS_FIELDS:
          return base
    if not metadata.extra:
      return TrajectoryMetadata
    subset_matches: list[type[TrajectoryMetadata]] = []
    superset_matches: list[type[TrajectoryMetadata]] = []
    for subclass, subclass_fields in cls._SUBCLASS_FIELDS.items():
      packed_extensions = metadata.extra.get(subclass.EXTENSIONS_KEY)
      if not isinstance(packed_extensions, Mapping) or not packed_extensions:
        continue
      unpromoted_keys = (
          packed_extensions.keys() - _PROMOTED_METADATA_EXTENSION_FIELDS
      )
      if not unpromoted_keys and all(
          getattr(metadata, key) is not None for key in packed_extensions
      ):
        continue
      if unpromoted_keys <= subclass_fields:
        subset_matches.append(subclass)
      elif subclass_fields <= unpromoted_keys:
        superset_matches.append(subclass)
    # In Python, `False < True` (0 < 1). To break equal-length ties in favor of
    # `cls`, `min()` uses `candidate is not cls` (False=0 for `cls`) and `max()`
    # uses `candidate is cls` (True=1 for `cls`).
    if subset_matches:
      return min(
          subset_matches,
          key=lambda candidate: (
              len(cls._SUBCLASS_FIELDS[candidate]),
              candidate is not cls,
          ),
      )
    if superset_matches:
      return max(
          superset_matches,
          key=lambda candidate: (
              len(cls._SUBCLASS_FIELDS[candidate]),
              candidate is cls,
          ),
      )
    return TrajectoryMetadata

  @classmethod
  def from_atif_metadata(cls: type[Self], metadata: TrajectoryMetadata) -> Self:
    """Rehydrates base ATIF TrajectoryMetadata into this metadata subclass."""
    if isinstance(metadata, cls):
      return metadata
    target_values_by_field = _unpack_subclass_values_from_extra(metadata, cls)
    return cls.model_validate(target_values_by_field)

  def _create_paired_trajectory(
      self,
      trajectory_cls: type[TrajectoryT],
      steps: Sequence[Any] | None,
      subagent_trajectories: Sequence[Any] | None,
      *,
      step_rehydrator: Callable[[Any], Any] | None = None,
      subagent_rehydrator: Callable[..., Any] | None = None,
      strict: bool = True,
      is_incomplete: bool = False,
  ) -> TrajectoryT:
    """Constructs `trajectory_cls` from this metadata, steps, and subagents.

    Verifies that `trajectory_cls` is a subclass of `type(self)` before
    instantiation so passing an incompatible trajectory class raises
    `TypeError`.

    Args:
      trajectory_cls: Concrete Trajectory class to build.
      steps: Sequence of step instances, or None.
      subagent_trajectories: Sequence of subagent trajectory instances, or None.
      step_rehydrator: Optional callable applied to each step before validation.
      subagent_rehydrator: Optional callable applied to each subagent trajectory
        before validation.
      strict: Whether to raise on validation or step-sequence errors. When
        False, skips corrupt items, retains the longest contiguous step prefix
        starting from `trajectory_cls.STEP_ID_START`, and, when incomplete,
        resets `status` and `total_reward` to `None` and sets
        `Trajectory.is_incomplete`.
      is_incomplete: Whether any step was already skipped as corrupted before
        calling this method.

    Returns:
      The constructed paired trajectory instance.

    Raises:
      TypeError: If `trajectory_cls` is not a subclass of `type(self)`.
    """
    # Completing a Trajectory is degenerate, and pydantic's parametrized
    # classes would fail this spuriously; exclude both.
    if not isinstance(self, Trajectory) and not issubclass(
        trajectory_cls, type(self)
    ):
      raise TypeError(
          f"Expected trajectory_cls to be a subclass of {type(self).__name__}"
      )
    metadata_fields = _get_field_names(type(self)) - {
        "steps",
        "subagent_trajectories",
    }
    data = {field: getattr(self, field) for field in metadata_fields}
    if strict:
      if steps is not None:
        data["steps"] = _rehydrate_sequence(steps, step_rehydrator)
      if subagent_trajectories is not None:
        data["subagent_trajectories"] = _rehydrate_sequence(
            subagent_trajectories,
            subagent_rehydrator,
        )
      return trajectory_cls(**data)

    rehydrated_steps: list[Any] = []
    if steps:
      for step in steps:
        try:
          rehydrated_step = (
              step_rehydrator(step) if step_rehydrator is not None else step
          )
          if not isinstance(rehydrated_step, Step):
            raise TypeError(
                f"Expected Step instance, got {type(rehydrated_step).__name__}"
            )
          rehydrated_steps.append(rehydrated_step)
        except Exception:  # pylint: disable=broad-exception-caught
          logging.warning(
              "Skipping corrupted step %s in trajectory %r.",
              getattr(step, "step_id", None),
              self.trajectory_id,
              exc_info=True,
          )
    sorted_steps = sorted(rehydrated_steps, key=lambda s: s.step_id)
    valid_steps: list[Any] = []
    expected_step_id = trajectory_cls.STEP_ID_START
    for step in sorted_steps:
      if step.step_id != expected_step_id:
        break
      valid_steps.append(step)
      expected_step_id += 1
    if steps is not None:
      data["steps"] = valid_steps
    if subagent_trajectories is not None:
      valid_subagents: list[Any] = []
      seen_subagent_ids: set[str] = set()
      for subagent_trajectory in subagent_trajectories:
        try:
          rehydrated_subagent = (
              subagent_rehydrator(subagent_trajectory, strict=False)
              if subagent_rehydrator is not None
              else subagent_trajectory
          )
          if not isinstance(rehydrated_subagent, Trajectory):
            raise TypeError(
                "Expected Trajectory instance, got"
                f" {type(rehydrated_subagent).__name__}"
            )
          subagent_id = rehydrated_subagent.trajectory_id
          if subagent_id is None or subagent_id in seen_subagent_ids:
            raise ValueError(
                f"Invalid or duplicate subagent trajectory_id: {subagent_id!r}"
            )
          seen_subagent_ids.add(subagent_id)
          valid_subagents.append(rehydrated_subagent)
        except Exception:  # pylint: disable=broad-exception-caught
          logging.warning(
              "Skipping corrupted subagent trajectory %r in trajectory %r.",
              getattr(subagent_trajectory, "trajectory_id", None),
              self.trajectory_id,
              exc_info=True,
          )
      data["subagent_trajectories"] = valid_subagents
    trajectory = trajectory_cls(**data)
    if not strict:
      self._reset_incomplete_outcome(
          trajectory,
          num_input_steps=len(steps) if steps is not None else 0,
          is_incomplete=is_incomplete,
      )
    return trajectory

  def _reset_incomplete_outcome(
      self,
      trajectory: Trajectory[Any],
      *,
      num_input_steps: int,
      is_incomplete: bool,
  ) -> None:
    """Clears completion fields and marks `trajectory` if it is incomplete."""
    num_valid_steps = len(trajectory.steps)
    expected_total = (
        self.final_metrics.total_steps
        if self.final_metrics is not None
        else None
    )
    tail_mismatch = self.status in ("COMPLETED", "SUCCEEDED") and (
        (expected_total is not None and num_valid_steps < expected_total)
        or (expected_total is None and num_valid_steps == 0)
    )
    if is_incomplete or num_valid_steps < num_input_steps or tail_mismatch:
      trajectory.status = None
      trajectory.total_reward = None
      trajectory._is_incomplete = True  # pylint: disable=protected-access

  @classmethod
  def _get_or_create_paired_trajectory_cls(cls) -> type[Trajectory[Any]]:
    """Resolves or dynamically synthesizes a paired Trajectory subclass for cls."""
    trajectory_base = globals().get("Trajectory")
    if trajectory_base is None:
      raise RuntimeError("Trajectory class is not yet defined.")
    if cls is TrajectoryMetadata:
      return trajectory_base
    if issubclass(cls, trajectory_base):
      return cls
    paired_cls = TrajectoryMetadata._PAIRED_TRAJECTORY_CLASSES.get(cls)
    if paired_cls is not None:
      return paired_cls
    for subcls in cls.__subclasses__():
      if issubclass(subcls, trajectory_base):
        TrajectoryMetadata._PAIRED_TRAJECTORY_CLASSES[cls] = subcls
        return subcls
    paired_cls = cast(
        type[Trajectory[Any]],
        type(
            f"{cls.__name__}Trajectory",
            (cls, trajectory_base),
            {
                "__module__": cls.__module__,
                "__doc__": (
                    f"Auto-synthesized Trajectory paired with {cls.__name__}."
                ),
            },
        ),
    )
    paired_cls.model_rebuild()
    parent_module = sys.modules.get(cls.__module__)
    if parent_module is not None:
      setattr(parent_module, paired_cls.__name__, paired_cls)
    TrajectoryMetadata._PAIRED_TRAJECTORY_CLASSES[cls] = paired_cls
    return paired_cls

  def create_trajectory(
      self,
      steps: Sequence[Any] | None = None,
      subagent_trajectories: Sequence[Any] | None = None,
      *,
      strict: bool = True,
      is_incomplete: bool = False,
  ) -> Trajectory[Any]:
    """Creates a full Trajectory from this metadata, steps, and subagents.

    When called on a `TrajectoryMetadata` subclass that does not override
    this method, automatically resolves or synthesizes the paired `Trajectory`
    subclass. Subclasses with custom step upcasting should override this
    method (for example, when rehydrating domain-specific step subclasses).

    Args:
      steps: Sequence of step instances, or None.
      subagent_trajectories: Sequence of subagent trajectory instances, or None.
      strict: Whether to enforce strict sequential step IDs and raise on step
        validation errors. When False, skips corrupted steps, retains the
        longest contiguous prefix starting from `STEP_ID_START`, and, when
        incomplete, resets `status` and `total_reward` to `None` and sets
        `Trajectory.is_incomplete`.
      is_incomplete: Whether any step was already skipped as corrupted before
        calling this method.

    Returns:
      The constructed trajectory instance.
    """
    trajectory_cls = self._get_or_create_paired_trajectory_cls()
    return self._create_paired_trajectory(
        trajectory_cls,
        steps,
        subagent_trajectories,
        strict=strict,
        is_incomplete=is_incomplete,
    )


StepT = TypeVar("StepT", bound=Step)


class Trajectory(TrajectoryMetadata, Generic[StepT]):
  """Root trajectory object containing the interaction history."""

  # First step_id in a well-formed trajectory; step_ids must be sequential
  # from here.
  STEP_ID_START: ClassVar[int] = 1

  steps: list[StepT] = pydantic.Field(
      default_factory=list,
      description="Sequential step history.",
  )
  subagent_trajectories: list[Trajectory[StepT]] | None = pydantic.Field(
      default=None,
      description="Array of embedded subagent trajectories.",
  )
  _is_incomplete: bool = pydantic.PrivateAttr(default=False)

  @property
  def is_incomplete(self) -> bool:
    """Whether steps were missing or unreadable in tolerant construction.

    Set by `create_trajectory(..., strict=False)` in three cases: a step was
    skipped or the steps were clipped at a gap; the caller passed
    `is_incomplete=True` for a step it could not read; or a `COMPLETED` or
    `SUCCEEDED` trajectory has fewer steps than `final_metrics.total_steps`, or
    no step when that total is unset. The same cases reset `status` and
    `total_reward`.

    The flag describes the steps of this trajectory, not those of its subagent
    trajectories. It is not serialized, and a trajectory rebuilt from this one,
    for instance by `from_atif_trajectory`, does not carry it. Copies do.
    """
    return self._is_incomplete

  @pydantic.field_validator("steps")
  @classmethod
  def validate_step_ids(cls, steps: list[StepT]) -> list[StepT]:
    """Validate that step_ids are sequential from `STEP_ID_START`."""
    for expected_step_id, step in enumerate(steps, start=cls.STEP_ID_START):
      if step.step_id != expected_step_id:
        steps.sort(key=lambda s: s.step_id)
        for sorted_expected_id, sorted_step in enumerate(
            steps, start=cls.STEP_ID_START
        ):
          if sorted_step.step_id != sorted_expected_id:
            raise ValueError(
                f"Expected step_id {sorted_expected_id} (sequential from"
                f" {cls.STEP_ID_START}), got {sorted_step.step_id}"
            )
        break
    return steps

  @pydantic.field_validator("subagent_trajectories")
  @classmethod
  def validate_embedded_subagent_trajectory_ids(
      cls, subagent_trajectories: list[Trajectory[StepT]] | None
  ) -> list[Trajectory[StepT]] | None:
    """Every embedded subagent must carry a unique, non-null trajectory_id."""
    if not subagent_trajectories:
      return subagent_trajectories
    seen: set[str] = set()
    for i, traj in enumerate(subagent_trajectories):
      if traj.trajectory_id is None:
        raise ValueError(
            f"subagent_trajectories[{i}].trajectory_id is required "
            "for embedded subagents."
        )
      if traj.trajectory_id in seen:
        raise ValueError(
            f"subagent_trajectories[{i}].trajectory_id: duplicate ID "
            f"'{traj.trajectory_id}'"
        )
      seen.add(traj.trajectory_id)
    return subagent_trajectories

  def add_step(
      self: "Trajectory[Step]",
      source: Source,
      message: str,
      *,
      timestamp: datetime.datetime | None = None,
      reasoning_content: str | None = None,
      tool_calls: list[ToolCall] | None = None,
      observation: Observation | None = None,
      metrics: Metrics | None = None,
      model_name: str | None = None,
      reasoning_effort: str | float | None = None,
      is_copied_context: bool | None = None,
      llm_call_count: int | None = None,
      extra: dict[str, Any] | None = None,
  ) -> Step:
    """Helper to create and append a step, automatically assigning step_id.

    Only builds a plain `Step`, so `self` is bound to `Trajectory[Step]`: a
    subclass that narrows `StepT` must override this method to build its own
    step type, and gets a type error at the call site if it does not.

    Args:
      source: Originator of the step (system, user, or agent).
      message: Dialogue message content.
      timestamp: When the step occurred; defaults to now, in UTC.
      reasoning_content: Agent's explicit internal reasoning or thoughts.
      tool_calls: Structured actions or tools invoked by the agent.
      observation: Environment feedback resulting from the step's actions.
      metrics: LLM operational and confidence metrics for this step.
      model_name: The specific LLM model used for this turn.
      reasoning_effort: Qualitative or quantitative measure of effort.
      is_copied_context: True if step was copied from a previous run.
      llm_call_count: Number of LLM inferences this step represents.
      extra: Custom step-level metadata.

    Returns:
      The newly created and appended step.
    """
    step_id = len(self.steps) + self.STEP_ID_START
    new_step = Step(
        step_id=step_id,
        timestamp=timestamp or datetime.datetime.now(datetime.timezone.utc),
        source=source,
        message=message,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
        observation=observation,
        metrics=metrics,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
        is_copied_context=is_copied_context,
        llm_call_count=llm_call_count,
        extra=extra,
    )
    self.steps.append(new_step)
    return new_step

  def get_metadata(self) -> TrajectoryMetadata:
    """Returns trajectory metadata (excluding steps and sub-trajectories)."""
    data = self.model_dump(exclude={"steps", "subagent_trajectories"})
    return TrajectoryMetadata(**data)

  def to_json_dict(self) -> dict[str, Any]:
    """Serializes the model to a dictionary suitable for JSON, excluding Nones."""
    return self.model_dump(exclude_none=True, mode="json")

  @classmethod
  def from_json_dict(cls, data: dict[str, Any]) -> Self:
    """Deserializes a dictionary into a Trajectory object."""
    return cls.model_validate(data)


TrajectoryT = TypeVar("TrajectoryT", bound=Trajectory[Any])

