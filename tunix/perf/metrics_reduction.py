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

"""Cross-process reduction of buffered metrics for multi-controller jobs.

When every JAX process buffers the metrics of its own share of the data (e.g.
host-local rollout), `reduce_metrics_across_processes` gives each buffered
metric the values of every process, so that its reducer computes the global
value. Processes name reducers and weighted metric types to each other by the
names they are registered under (`register_reducer`,
`register_weighted_metric_type`) and send values as numeric arrays; nothing is
pickled.

The NumPy reducers are built in. Modules that define other reducers or
weighted metric types register them when they are imported: `tunix.sft.utils`
registers `weighted_mean` and `WeightedMetric`, and `tunix.rl.common` registers
`global_weighted_mean`, `mean_of_means` and `PearsonMetric`.

Unlike `tunix.perf.metrics`, this module depends on JAX.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
from typing import Any, Callable, Mapping, Sequence

from absl import logging
import jax
from jax.experimental import multihost_utils
import numpy as np


class GlobalMetrics(dict):
  """Buffered metrics that already hold the values of every process.

  `reduce_metrics_across_processes` returns this type: the metrics of a
  `tunix.perf.metrics.MetricsBuffer` whose reducible metrics need no further
  collective, so logging them may run on any thread.
  """


# Reducers that processes can name to each other, by name. A metric is reduced
# across processes only if its reducer is registered: processes exchange its
# name, never the callable. Every process must register the same reducers.
_REDUCERS: dict[str, Callable[..., Any]] = {}
# The weighted metric types whose values processes can send, by wire tag.
_WEIGHTED_TYPES: dict[str, type[Any]] = {}
# The fields of a weighted metric (`tunix.sft.utils.is_weighted_metric`).
_WEIGHTED_METRIC_FIELDS = ("unreduced_sum", "denominator", "eps", "min_denom")
# A metric's state in one process's payload.
_SENT = "sent"  # Its values and reducer name.
_GLOBAL = "global"  # Its values are already global; nothing is sent.
_UNSENDABLE = "unsendable"  # Its values cannot be sent.
_UNREGISTERED = "unregistered"  # Its reducer is not registered.


def _same_definition(registered: Any, new: Any) -> bool:
  """Whether `new` is `registered`, or the same definition imported again.

  Importing a module again (e.g. after a test removed it from `sys.modules`)
  defines its functions and classes again, as new objects. They are the same
  definition if they have the same module and qualified name; lambdas and
  local definitions only match themselves.

  Args:
    registered: A registered reducer or weighted metric type.
    new: The reducer or weighted metric type to register.

  Returns:
    Whether registering `new` in place of `registered` changes nothing.
  """
  if new is registered:
    return True
  module = getattr(registered, "__module__", None)
  qualname = getattr(registered, "__qualname__", None)
  return (
      isinstance(module, str)
      and isinstance(qualname, str)
      and "<" not in qualname
      and getattr(new, "__module__", None) == module
      and getattr(new, "__qualname__", None) == qualname
  )


def register_reducer(name: str, reducer: Callable[..., Any]) -> None:
  """Registers a metric reducer for `reduce_metrics_across_processes`.

  Processes refer to a reducer by its registered name. A metric whose reducer
  is not registered is not logged under multi-controller cross-process
  reduction (see `reduce_metrics_across_processes`). Register custom reducers
  on every process, e.g. at import time. Registering the same pair again does
  nothing, also when a module that registers a reducer is imported again.

  Built in: `mean`, `sum`, `min`, `max`, `std` and their NaN-aware NumPy
  variants (`nanmean`, ...). `tunix.sft.utils` registers `weighted_mean`
  (`weighted_metric_mean`, which also reduces `PearsonMetric`), and
  `tunix.rl.common` registers `global_weighted_mean` and `mean_of_means`.

  Args:
    name: The reducer's name.
    reducer: The reducer. It is called on the values of every process.

  Raises:
    TypeError: `reducer` is not callable.
    ValueError: `name` is empty, or `name` or `reducer` is registered with
      another reducer or name.
  """
  if not isinstance(name, str) or not name:
    raise ValueError(f"A reducer name must be a non-empty string: {name!r}.")
  if not callable(reducer):
    raise TypeError(f"Reducer {name!r} is not callable: {reducer!r}.")
  registered = _REDUCERS.get(name)
  if registered is not None:
    if _same_definition(registered, reducer):
      return
    raise ValueError(
        f"Reducer name {name!r} is already registered for {registered!r}."
    )
  registered_name = _reducer_name(reducer)
  if registered_name is not None:
    raise ValueError(
        f"{reducer!r} is already registered as {registered_name!r}."
    )
  _REDUCERS[name] = reducer


def _reducer_name(reducer: Any) -> str | None:
  """The registered name of `reducer` (by identity), or None."""
  for name, registered in _REDUCERS.items():
    if registered is reducer:
      return name
  return None


def register_weighted_metric_type(tag: str, cls: type[Any]) -> None:
  """Registers a weighted metric type for `reduce_metrics_across_processes`.

  A weighted metric (a value with `unreduced_sum`, `denominator`, `eps` and
  `min_denom`, like `tunix.sft.utils.WeightedMetric`) travels as its numeric
  fields and the registered tag of its type, and every process rebuilds it as
  `cls(unreduced_sum=..., denominator=..., eps=..., min_denom=...)`, so that
  its reducer sees the real numerator and denominator of every process. A
  weighted metric of an unregistered type travels as the type registered as
  `weighted` if it has no custom `reduce`, and cannot be sent otherwise.
  Register custom types on every process, e.g. at import time. Registering the
  same pair again does nothing, also when a module that registers a type is
  imported again.

  `tunix.sft.utils` registers `weighted` (`WeightedMetric`), and
  `tunix.rl.common` registers `pearson` (`PearsonMetric`).

  Args:
    tag: The type's tag in the payloads that processes exchange.
    cls: The weighted metric type.

  Raises:
    TypeError: `cls` is not a class.
    ValueError: `tag` is empty, or `tag` or `cls` is registered with another
      type or tag.
  """
  if not isinstance(tag, str) or not tag:
    raise ValueError(
        f"A weighted metric tag must be a non-empty string: {tag!r}."
    )
  if not isinstance(cls, type):
    raise TypeError(f"Weighted metric type {tag!r} is not a class: {cls!r}.")
  registered = _WEIGHTED_TYPES.get(tag)
  if registered is not None:
    if _same_definition(registered, cls):
      return
    raise ValueError(
        f"Weighted metric tag {tag!r} is already registered for {registered!r}."
    )
  for registered_tag, registered_cls in _WEIGHTED_TYPES.items():
    if registered_cls is cls:
      raise ValueError(f"{cls!r} is already registered as {registered_tag!r}.")
  _WEIGHTED_TYPES[tag] = cls


for _name, _reducer in (
    ("mean", np.mean),
    ("sum", np.sum),
    ("min", np.min),
    ("max", np.max),
    ("std", np.std),
    ("nanmean", np.nanmean),
    ("nansum", np.nansum),
    ("nanmin", np.nanmin),
    ("nanmax", np.nanmax),
    ("nanstd", np.nanstd),
):
  register_reducer(_name, _reducer)
del _name, _reducer


def _is_weighted_metric(value: Any) -> bool:
  return all(hasattr(value, field) for field in _WEIGHTED_METRIC_FIELDS)


def _weighted_tag(value: Any) -> str | None:
  """The wire tag of weighted metric `value`, or None if it cannot be sent."""
  for tag, cls in _WEIGHTED_TYPES.items():
    if type(value) is cls:  # pylint: disable=unidiomatic-typecheck
      return tag
  if getattr(type(value), "reduce", None) is None and "weighted" in (
      _WEIGHTED_TYPES
  ):
    # No custom reduction: it reduces like a `WeightedMetric`.
    return "weighted"
  return None


def _is_numeric_dtype(dtype: np.dtype) -> bool:
  """Whether values of `dtype` are numbers (sent as their raw bytes)."""
  return dtype.kind in "biufc" or dtype.type.__module__ == "ml_dtypes"


def _numeric_array(value: Any) -> np.ndarray | None:
  """`value` as a numeric, native-endian array, or None if it is not one."""
  if isinstance(value, (str, bytes)):
    return None
  try:
    array = np.asarray(value)
  except (TypeError, ValueError):
    return None
  if not _is_numeric_dtype(array.dtype):
    return None
  if not array.dtype.isnative:
    array = array.astype(array.dtype.newbyteorder("="))
  return array


def _encode_value(value: Any) -> tuple[list[Any], list[np.ndarray]] | None:
  """Describes one host value for the wire.

  Args:
    value: One buffered value of a metric, on the host.

  Returns:
    `(JSON descriptor, arrays to send)`, or None if `value` is not numeric or
    an unknown kind of weighted metric.
  """
  if _is_weighted_metric(value):
    tag = _weighted_tag(value)
    unreduced_sum = _numeric_array(value.unreduced_sum)
    denominator = _numeric_array(value.denominator)
    if tag is None or unreduced_sum is None or denominator is None:
      return None
    fields = [unreduced_sum, denominator]
    bounds = []
    for bound in (value.eps, value.min_denom):
      bounds.append(None if bound is None else float(bound))
    descriptor = ["w", tag, *bounds] + [
        [field.dtype.name, list(field.shape)] for field in fields
    ]
    return descriptor, fields
  array = _numeric_array(value)
  if array is None:
    return None
  return ["a", array.dtype.name, list(array.shape)], [array]


def _encode_values(
    values: Sequence[Any], arrays: list[np.ndarray]
) -> list[Any] | None:
  """Describes host `values` for the wire and appends their arrays to `arrays`.

  Args:
    values: The buffered values of one metric, on the host.
    arrays: The arrays of the payload so far.

  Returns:
    One JSON descriptor per value, or None (and `arrays` unchanged) if some
    value is not numeric or an unknown kind of weighted metric.
  """
  descriptors, new_arrays = [], []
  for value in values:
    encoded = _encode_value(value)
    if encoded is None:
      return None
    descriptor, value_arrays = encoded
    descriptors.append(descriptor)
    new_arrays.extend(value_arrays)
  arrays.extend(new_arrays)
  return descriptors


def _wire_array_spec(spec: Any) -> tuple[np.dtype, tuple[int, ...]]:
  """The validated (dtype, shape) of an array descriptor `[dtype, shape]`."""
  dtype_name, shape = spec
  try:
    dtype = np.dtype(dtype_name) if isinstance(dtype_name, str) else None
  except TypeError:
    dtype = None
  if dtype is None or not _is_numeric_dtype(dtype):
    raise ValueError(f"Non-numeric dtype in a metrics payload: {dtype_name!r}.")
  if not isinstance(shape, list) or not all(
      isinstance(n, int) and n >= 0 for n in shape
  ):
    raise ValueError(f"Bad shape in a metrics payload: {shape!r}.")
  return dtype, tuple(shape)


def _value_specs(descriptor: Any) -> list[Any]:
  """The array descriptors of one value descriptor, in payload order."""
  if descriptor[0] == "a":
    return [descriptor[1:]]
  if descriptor[0] == "w":
    return descriptor[4:]
  raise ValueError(f"Bad value in a metrics payload: {descriptor!r}.")


def _nbytes(descriptors: list[Any]) -> int:
  total = 0
  for descriptor in descriptors:
    for spec in _value_specs(descriptor):
      dtype, shape = _wire_array_spec(spec)
      total += dtype.itemsize * math.prod(shape)
  return total


@dataclasses.dataclass(frozen=True)
class _Payload:
  """One process's metrics as gathered (see `reduce_metrics_across_processes`).

  Attributes:
    metrics: name -> (state, reducer name or description, value descriptors,
      byte offset of the values in `data`).
    reducers: The reducer names registered on the process.
    weighted_types: The weighted metric tags registered on the process.
    data: The raw bytes of every sent array.
    error: Exception summary from this process if local metric encoding failed,
      or None.
  """

  metrics: dict[str, tuple[str, str | None, list[Any] | None, int]]
  reducers: frozenset[str]
  weighted_types: frozenset[str]
  data: memoryview
  error: str | None = None

  @classmethod
  def parse(cls, payload: bytes) -> "_Payload":
    """Parses the bytes that `_pack` made, validating every array spec."""
    size = int.from_bytes(payload[:8], "little")
    manifest = json.loads(payload[8 : 8 + size].decode("utf-8"))
    data = memoryview(payload)[8 + size :]
    metrics, offset = {}, 0
    for name, state, reducer, descriptors in manifest["metrics"]:
      metrics[name] = (state, reducer, descriptors, offset)
      if state == _SENT:
        offset += _nbytes(descriptors)
    if offset != len(data):
      raise ValueError(
          f"Metrics payload holds {len(data)} bytes of values, not {offset}."
      )
    return cls(
        metrics,
        frozenset(manifest["reducers"]),
        frozenset(manifest["weighted_types"]),
        data,
        error=manifest["error"],
    )

  def values(self, name: str) -> list[Any]:
    """Decodes the values that this process sent for metric `name`."""
    _, _, descriptors, offset = self.metrics[name]
    if descriptors is None:
      return []
    values = []
    for descriptor in descriptors:
      arrays = []
      for spec in _value_specs(descriptor):
        dtype, shape = _wire_array_spec(spec)
        count = math.prod(shape)
        arrays.append(
            np.frombuffer(self.data, dtype, count, offset).reshape(shape).copy()
        )
        offset += dtype.itemsize * count
      if descriptor[0] == "w":
        values.append(
            _WEIGHTED_TYPES[descriptor[1]](
                unreduced_sum=arrays[0],
                denominator=arrays[1],
                eps=descriptor[2],
                min_denom=descriptor[3],
            )
        )
      else:
        values.append(arrays[0][()] if arrays[0].ndim == 0 else arrays[0])
    return values


def _pack(manifest: dict[str, Any], arrays: Sequence[np.ndarray]) -> bytes:
  text = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
  return b"".join(
      [len(text).to_bytes(8, "little"), text, *(a.tobytes() for a in arrays)]
  )


def _allgather_bytes(payload: bytes) -> list[bytes]:
  """Gathers one byte string from every JAX process, in process order.

  This is a collective: every process must call it at the same point of the
  program, from the thread that issues the other multi-process computations.
  The bytes travel as `uint8` arrays through
  `multihost_utils.process_allgather`.

  Args:
    payload: This process's bytes.

  Returns:
    The payload of every process, indexed by process index.
  """
  local = np.frombuffer(payload, dtype=np.uint8)
  with jax.transfer_guard("allow"):
    sizes = np.asarray(
        multihost_utils.process_allgather(np.asarray([local.size], np.int32))
    ).reshape(-1)
    # Pad to a power of two so the gather compiles for few distinct shapes.
    width = 1 << max(int(sizes.max()) - 1, 0).bit_length()
    padded = np.zeros((width,), np.uint8)
    padded[: local.size] = local
    gathered = np.asarray(multihost_utils.process_allgather(padded)).reshape(
        sizes.size, width
    )
  return [gathered[i, : sizes[i]].tobytes() for i in range(sizes.size)]


def _union_values(value_lists: Sequence[list[Any]]) -> list[Any]:
  """Concatenates every process's values of one metric, in process order.

  Numeric values of different shapes (per-example arrays of different lengths,
  or an empty array from a process without valid items) are flattened into one
  array, so an elementwise reducer (mean, min, max, sum) sees every value once
  instead of failing on a ragged list.

  Args:
    value_lists: The values of each process.

  Returns:
    The values of all processes.
  """
  values = [value for value_list in value_lists for value in value_list]
  if any(_is_weighted_metric(value) for value in values):
    return values
  arrays = [np.asarray(value) for value in values]
  if len({array.shape for array in arrays}) > 1:
    return [np.concatenate([array.reshape(-1) for array in arrays])]
  return values


def _describe(reducer: Any) -> str:
  module = getattr(reducer, "__module__", None)
  name = getattr(reducer, "__qualname__", None) or repr(reducer)
  return f"{module}.{name}" if module else name


def _local_entry(
    name: str,
    values: Sequence[Any],
    reducer: Callable[..., Any],
    arrays: list[np.ndarray],
) -> list[Any]:
  """This process's wire entry of one reducible metric."""
  if any(
      isinstance(x, jax.Array) and not x.is_fully_addressable
      for x in jax.tree.leaves(list(values))
  ):
    # Computed by a multi-process program: already global.
    return [name, _GLOBAL, None, None]
  reducer_name = _reducer_name(reducer)
  if reducer_name is None:
    return [name, _UNREGISTERED, _describe(reducer), None]
  host_values = jax.device_get(list(values))
  try:
    descriptors = _encode_values(host_values, arrays)
  except (TypeError, ValueError):
    descriptors = None
  if descriptors is None:
    return [name, _UNSENDABLE, None, None]
  return [name, _SENT, reducer_name, descriptors]


def _drop_reason(
    entries: Sequence[tuple[int, tuple[str, str | None, Any, int]]],
    payloads: Sequence[_Payload],
) -> str | None:
  """Why no process may log a metric, from every process's entry of it.

  Args:
    entries: (process index, wire entry) of every process that buffered the
      metric.
    payloads: Every process's payload.

  Returns:
    The reason, or None if the metric is logged.
  """
  states = collections.defaultdict(list)
  for process, (state, _, _, _) in entries:
    states[state].append(process)
  if _UNSENDABLE in states:
    return (
        f"its values could not be sent from process(es) {states[_UNSENDABLE]}"
    )
  if _UNREGISTERED in states:
    described = next(e[1] for _, e in entries if e[0] == _UNREGISTERED)
    return (
        f"its reducer {described} is not registered on process(es)"
        f" {states[_UNREGISTERED]}; register it with"
        " tunix.perf.metrics_reduction.register_reducer on every process"
    )
  if len(states) > 1:
    return (
        f"its values are already global on process(es) {states[_GLOBAL]} but"
        f" not on process(es) {states[_SENT]}"
    )
  if _SENT not in states:
    return None  # Already global on every process that buffered it.
  by_reducer = collections.defaultdict(list)
  for process, (_, reducer, _, _) in entries:
    by_reducer[reducer].append(process)
  if len(by_reducer) > 1:
    return f"its reducer differs across processes: {dict(by_reducer)}"
  (reducer,) = by_reducer
  missing = [
      p for p, payload in enumerate(payloads) if reducer not in payload.reducers
  ]
  if missing:
    return f"its reducer {reducer} is not registered on process(es) {missing}"
  tags = {
      descriptor[1]
      for _, (_, _, descriptors, _) in entries
      for descriptor in descriptors
      if descriptor[0] == "w"
  }
  missing = [
      p
      for p, payload in enumerate(payloads)
      if not tags <= payload.weighted_types
  ]
  if missing:
    return (
        f"its weighted metric types {sorted(tags)} are not known on"
        f" process(es) {missing}"
    )
  return None


def _global_metric(
    name: str,
    local: tuple[Sequence[Any], Callable[..., Any] | None] | None,
    payloads: Sequence[_Payload],
) -> tuple[Sequence[Any], Callable[..., Any] | None] | None:
  """One metric of `reduce_metrics_across_processes`, from every payload.

  Args:
    name: The metric's name.
    local: This process's `(buffered values, reducer)` of the metric, or None if
      this process did not buffer it.
    payloads: Every process's payload.

  Returns:
    The metric's entry in the result: `(values of all processes, reducer)`,
    or `local` if no process sent its values (no reducer, or values that are
    already global). None if the result has no entry for it.
  """
  entries = [
      (process, payload.metrics[name])
      for process, payload in enumerate(payloads)
      if name in payload.metrics
  ]
  if not entries:  # No process has a reducer for it.
    return local
  reason = _drop_reason(entries, payloads)
  if reason is not None:
    logging.warning(
        "Cross-process metrics: not logging metric %s on any process: %s.",
        name,
        reason,
    )
    return None
  if entries[0][1][0] == _GLOBAL:
    return local
  reducer = None if local is None else local[1]
  if reducer is None:  # Buffered by other processes only.
    reducer_name = entries[0][1][1]
    assert reducer_name is not None
    reducer = _REDUCERS[reducer_name]
  return (
      _union_values([payloads[p].values(name) for p, _ in entries]),
      reducer,
  )


def reduce_metrics_across_processes(
    metrics: Mapping[str, tuple[Sequence[Any], Callable[..., Any] | None]],
) -> GlobalMetrics:
  """Gives every buffered metric the values of every JAX process.

  For multi-controller jobs where every process buffers metrics of its own
  share of the data (e.g. host-local rollout) and process 0 logs them. Every
  process gathers every other process's buffered values of each reducible
  metric (one with a reducer), so the reducer runs over what one controller
  would have buffered for the whole global batch:
    * per-example values (one value per row or item, e.g. per-row rewards)
      reduced by mean (global sum / global count), min, max, sum, std or
      their NaN-aware variants give exactly the global value;
    * per-call extrema and sums (`np.max` of each call's values, reduced by
      `np.max`) also do;
    * `WeightedMetric` values, including `PearsonMetric`, keep their real
      numerators and denominators (sufficient statistics), so every process
      is weighted by its real denominator;
    * a per-call scalar mean (`np.mean` of each call's values, reduced by
      `np.mean`) becomes the unweighted mean of every process's per-call
      means. That is the global mean only if every call has the same
      denominator; to export a mean with a data-dependent denominator exactly,
      buffer per-example values or a `WeightedMetric`.
  A process that buffered no values for a metric contributes nothing, and a
  metric that only some processes buffered is returned on every process.

  Processes exchange each metric's values as numeric arrays (raw bytes of
  whitelisted dtypes, described by a JSON manifest) through
  `multihost_utils.process_allgather`, its reducer by its registered name
  (`register_reducer`) and weighted metric types by their registered tags
  (`register_weighted_metric_type`); nothing is pickled.

  A metric is dropped, with a warning on every process, if some process cannot
  send it: its values are not numeric (or are weighted metrics of a type that
  cannot be sent, see `register_weighted_metric_type`), its reducer is not
  registered (a lambda, say; register it with `register_reducer` to keep the
  metric), its reducer differs across processes or is not registered on every
  process, or its values are already global (computed by a multi-process
  program) on some processes but not on others. Every process decides this
  from the same gathered payloads, so all processes return the same metrics.
  A metric whose values are already global on every process that buffered it
  is returned as buffered. Metrics without a reducer (strings, perf timings)
  are not sent and are returned as buffered.

  This is a collective: every process must call it at the same point, on the
  thread that issues the other multi-process computations. If local metric
  preparation raises an unexpected exception (e.g. a `jax.device_get` failure)
  on some process, that process still participates in the all-gather with an
  error status so healthy peers do not hang; the failing process then re-raises
  its original exception and healthy peers raise a `RuntimeError`.

  Args:
    metrics: `{name: (buffered values, reducer or None)}`, e.g.
      `MetricsBuffer.metrics`.

  Returns:
    `{name: (values of all processes, reducer)}`, plus the metrics without a
    reducer, marked as already global.

  Raises:
    RuntimeError: Another process raised an unexpected error while preparing
      its local metrics.
    Exception: This process raised an unexpected error while preparing its
      local metrics.
  """
  entries, arrays = [], []
  try:
    for name, (values, reducer) in metrics.items():
      if reducer is not None:
        entries.append(_local_entry(name, values, reducer, arrays))
  except Exception as local_error:  # pylint: disable=broad-exception-caught
    error_manifest = {
        "metrics": [],
        "reducers": [],
        "weighted_types": [],
        "error": f"{type(local_error).__name__}: {local_error}",
    }
    try:
      _allgather_bytes(_pack(error_manifest, []))
    except Exception as gather_error:
      raise local_error from gather_error
    raise
  manifest = {
      "metrics": entries,
      "reducers": sorted(_REDUCERS),
      "weighted_types": sorted(_WEIGHTED_TYPES),
      "error": None,
  }
  payloads = [
      _Payload.parse(payload)
      for payload in _allgather_bytes(_pack(manifest, arrays))
  ]
  failed = [
      (p, p_obj.error)
      for p, p_obj in enumerate(payloads)
      if p_obj.error is not None
  ]
  if failed:
    failed_procs = [p for p, _ in failed]
    details = "; ".join(f"process {p}: {msg}" for p, msg in failed)
    raise RuntimeError(
        f"Cross-process metrics: failed on process(es) {failed_procs}, so"
        f" process {jax.process_index()} stops too ({details})."
    )

  names = dict.fromkeys(metrics)
  for payload in payloads:
    names.update(dict.fromkeys(payload.metrics))
  reduced = GlobalMetrics()
  for name in names:
    entry = _global_metric(name, metrics.get(name), payloads)
    if entry is not None:
      reduced[name] = entry
  return reduced
