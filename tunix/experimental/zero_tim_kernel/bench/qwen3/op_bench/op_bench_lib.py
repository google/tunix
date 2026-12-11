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
"""Op-level harness: Zero-TIM Pallas ops vs native baselines.

A spec module (`specs_*.py`) exposes `cases() -> list[OpCase]`. Each `OpCase`
is one op at one shape with several `Impl`s (`'zero_tim'` plus baselines such
as `'xla'`). `run_case` measures every impl in the same process:

* forward: `jax.jit(fn)`;
* forward+backward: `jax.jit` of `jax.vjp` w.r.t. `grad_argnums`, applied to
  a fixed random cotangent; the program returns the forward output and the
  gradients, so neither half can be dead-code eliminated.

Inputs are placed on device once; every program is compiled before timing
(compile time excluded). Timing is profiler device time: after `warmup`
untraced rounds, one `jax.profiler` trace per case runs `iters` rounds, each
round calling every impl's fwd and fwd+bwd program once (blocking), impls
interleaved round-robin. Every program is jitted under a unique name, so its
`XLA Modules` events on TPU 0 are attributed exactly:

* `ms`: median per-call module duration (device time of the whole program,
  including its launch on the device);
* `busy`: median per-call length of the union of the `XLA Ops` intervals
  inside the module (device busy time: in-module idle gaps excluded, nested
  ops such as a `while` and its body, and overlapping async ops, counted
  once);
* `wall`: median host wall time of one blocking dispatch (what a caller that
  syncs every step sees; ~0.1 ms on 1 chip, ~0.4 ms on a 4-chip mesh).

`floor` is the same `ms` for a trivial `x * 2` program on one (8, 128) bf16
tile (replicated over the case's mesh if any): rows near it carry no kernel
signal. Off TPU (CPU smoke tests) there is no trace and `ms` = `wall`.
With `OP_BENCH_TOP_OPS=k` in the environment, the top-k in-module XLA ops of
every program (median ms per call) are printed for attribution.

The fwd+bwd cotangent is drawn once per case from the first successful impl's
output (f32 normal, cast to and sharded like each output leaf) and shared by
all impls, so impls must return the same output structure, shapes and dtypes;
an impl whose output sharding differs pays a reshard of the cotangent inside
its fwd+bwd program.

Memory is XLA's `compiled.memory_analysis()` HBM temporary arena per device
(`total_allocation_bytes - indefinite_allocations`, falling back to
`temp_size_in_bytes`). HBM BW %
is roofline-style: the case's unique per-device I/O bytes (operands + results;
plus cotangent + gradients for fwd+bwd) over (time x peak HBM BW). It is the
same byte count for every impl of a case, so it ranks impls like the time
does, but says how far each is from the memory roofline. XLA's own
`cost_analysis()['bytes accessed']` is recorded too (`xla_*_gb`); it does not
see inside Pallas/Mosaic custom calls, so it is informational only.

Errors are max |a - b| and max per-leaf normwise max |a - b| / max |b| over all
leaves, against the `'zero_tim'` impl (forward output and gradients) and, if
the case provides `reference`, against a float64 reference of the forward
output.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import dataclasses
import functools
import glob
import json
import math
import os
import re
import statistics
import tempfile
import time
import traceback
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import model_contracts

ZERO_TIM = 'zero_tim'
_MB = 1024.0 * 1024.0

# Qwen3-8B at TP=4 (only configuration in scope).
TP = 4
CONTRACT = model_contracts.find_contract(hidden_size=4096, tp_size=TP)
HIDDEN = CONTRACT.hidden_size  # 4096
INTERMEDIATE = CONTRACT.intermediate_size  # 12288
NUM_Q_HEADS = CONTRACT.num_attention_heads  # 32
NUM_KV_HEADS = CONTRACT.num_kv_heads  # 8
HEAD_DIM = CONTRACT.head_dim  # 128
VOCAB = CONTRACT.vocab_size  # 151936
NORM_EPS = 1e-6
ROPE_THETA = 1_000_000  # int, like `tunix.models.qwen3.model.ModelConfig`.

M_DECODE = (1, 8, 32, 128)
M_PREFILL = (1024, 4096, 16384)


def m_sweep() -> list[tuple[str, int]]:
  """`(label, M)` pairs: `decode_m{M}` then `train_m{M}`."""
  return [(f'decode_m{m}', m) for m in M_DECODE] + [
      (f'train_m{m}', m) for m in M_PREFILL
  ]


# Peak dense bf16 FLOP/s and HBM bandwidth (bytes/s) per chip, keyed by a
# lower-case substring of `jax.Device.device_kind` (more specific entries first
# so `'v5 lite'` / `'v5e'` match before `'v5'`, which JAX reports for TPU v5p).
_CHIP_PEAKS: tuple[tuple[str, float, float], ...] = (
    ('v5 lite', 197e12, 819e9),
    ('v5e', 197e12, 819e9),
    ('v5', 459e12, 2765e9),
    ('v6', 918e12, 1640e9),
    ('v4', 275e12, 1228e9),
)


def chip_peaks(
    device_kind: str | None = None,
) -> tuple[str, float | None, float | None]:
  """`(device_kind, peak bf16 FLOP/s, peak HBM B/s)` of device 0."""
  kind = (
      str(jax.devices()[0].device_kind) if device_kind is None else device_kind
  )
  low = kind.lower()
  for key, flops, bw in _CHIP_PEAKS:
    if key in low:
      return kind, flops, bw
  return kind, None, None


def peak_hbm_bw(device_kind: str | None = None) -> float | None:
  return chip_peaks(device_kind)[2]


def tp_mesh(tp: int = TP) -> jax.sharding.Mesh:
  """The bench's `('fsdp', 'tp')` mesh of shape `(1, tp)`."""
  devices = jax.devices()
  if len(devices) < tp:
    raise ValueError(f'need {tp} devices, have {len(devices)}')
  return jax.sharding.Mesh(
      np.asarray(devices[:tp]).reshape(1, tp), ('fsdp', 'tp')
  )


def put(x: Any, mesh: jax.sharding.Mesh | None, *spec) -> jax.Array:
  """Places `x` on device (sharded as `PartitionSpec(*spec)` if `mesh`)."""
  if mesh is None:
    return jax.device_put(x)
  return jax.device_put(
      x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))
  )


def random_bf16(key: jax.Array, shape, scale: float = 1.0) -> jax.Array:
  return (jax.random.normal(key, shape, jnp.float32) * scale).astype(
      jnp.bfloat16
  )


@dataclasses.dataclass(frozen=True)
class Impl:
  name: str  # 'zero_tim' | 'xla' | 'tokamax_<impl>' | ...
  fn: Callable[..., Any]  # Takes *case args, returns array or pytree.


@dataclasses.dataclass(frozen=True)
class OpCase:
  """One op at one shape, with the impls to compare."""

  op: str  # 'rmsnorm', 'norm_qkv', ...
  label: str  # 'decode_m8', 'train_m4096', ...
  make_args: Callable[[jax.Array], tuple[Any, ...]]  # Key -> device args.
  impls: tuple[Impl, ...]
  # Args differentiated in fwd+bwd (random f32 cotangent of the output, cast
  # to the output dtype). Empty: forward only.
  grad_argnums: tuple[int, ...] = ()
  mesh: jax.sharding.Mesh | None = None
  # Optional `(impl_fn, key) -> {'decode_vs_prefill': bool, ...}`, run per
  # impl (see `rows_invariant`).
  invariance: (
      Callable[[Callable[..., Any], jax.Array], dict[str, bool]] | None
  ) = None
  # Optional `(*args) -> float64 numpy output pytree` of the forward.
  reference: Callable[..., Any] | None = None
  note: str = ''


@dataclasses.dataclass
class Row:
  """Measurements of one impl on one case."""

  op: str
  label: str
  impl: str
  # Medians over `iters` interleaved calls (see module docstring).
  floor_ms: float = math.nan
  fwd_ms: float = math.nan
  fwdbwd_ms: float = math.nan
  fwd_busy_ms: float = math.nan
  fwdbwd_busy_ms: float = math.nan
  fwd_wall_ms: float = math.nan
  fwdbwd_wall_ms: float = math.nan
  # Whether the compiled program has an XLA cross-program prefetch.
  fwd_xprefetch: bool | None = None
  fwdbwd_xprefetch: bool | None = None
  fwd_temp_mb: float = math.nan
  fwdbwd_temp_mb: float = math.nan
  fwd_io_mb: float = math.nan
  fwdbwd_io_mb: float = math.nan
  fwd_bw_pct: float = math.nan
  fwdbwd_bw_pct: float = math.nan
  xla_fwd_gb: float = math.nan
  xla_fwdbwd_gb: float = math.nan
  # vs the 'zero_tim' impl.
  fwd_max_abs: float = math.nan
  fwd_max_rel: float = math.nan
  bwd_max_abs: float = math.nan
  bwd_max_rel: float = math.nan
  # vs the case's float64 reference (forward).
  ref_max_abs: float = math.nan
  ref_max_rel: float = math.nan
  invariance: dict[str, bool] = dataclasses.field(default_factory=dict)
  error: str = ''


# ----------------------------------------------------------------------------
# Helpers for spec modules.
# ----------------------------------------------------------------------------


def bitwise_equal(a: Any, b: Any) -> bool:
  """True iff every leaf has identical dtype, shape and bit pattern."""
  la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
  if len(la) != len(lb):
    return False
  for x, y in zip(la, lb):
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != y.dtype or x.shape != y.shape:
      return False
    if x.tobytes() != y.tobytes():
      return False
  return True


def _leading_rows(x: np.ndarray, *, m: int, axis: int) -> np.ndarray:
  return np.take(x, np.arange(m), axis=axis)


def rows_invariant(
    fn: Callable[..., Any],
    args: Sequence[Any],
    row_argnums: Sequence[int],
    sizes: Sequence[int],
    out_row_axis: int = 0,
) -> bool:
  """Batch invariance: rows `[:m]` of `fn(*args)` == `fn(*args_sliced_to_m)`.

  Slices axis 0 of the args in `row_argnums` (other args are passed as-is)
  and compares every output leaf's leading `m` rows (along `out_row_axis`)
  bitwise, for each `m` in `sizes`. Sliced args keep their sharding spec.

  Args:
    fn: The impl function.
    args: The full-size args (device arrays).
    row_argnums: Args whose axis 0 is the row (token) axis.
    sizes: Row counts to compare against the full run.
    out_row_axis: Row axis of the output leaves.

  Returns:
    Whether all sizes match bitwise.
  """
  jfn = jax.jit(fn)
  full = jax.device_get(jfn(*args))
  for m in sizes:
    sub = list(args)
    for i in row_argnums:
      x = args[i]
      sliced = x[:m]
      sharding = getattr(x, 'sharding', None)
      if isinstance(sharding, jax.sharding.NamedSharding):
        sliced = jax.device_put(sliced, sharding)
      sub[i] = sliced
    small = jax.device_get(jfn(*sub))
    head = jax.tree.map(
        functools.partial(_leading_rows, m=m, axis=out_row_axis), full
    )
    if not bitwise_equal(head, small):
      return False
  return True


# ----------------------------------------------------------------------------
# Measurement.
# ----------------------------------------------------------------------------


def _shard_bytes(tree: Any) -> int:
  """Per-device bytes of a pytree of arrays (device 0's shard)."""
  total = 0
  for leaf in jax.tree.leaves(tree):
    if isinstance(leaf, jax.Array) and leaf.addressable_shards:
      total += leaf.addressable_shards[0].data.nbytes
    else:
      total += np.asarray(leaf).nbytes
  return total


def _memory(compiled) -> float:
  """Per-device HBM temporary arena (MB) from `compiled.memory_analysis()`."""
  try:
    stats = compiled.memory_analysis()
  except Exception:  # pylint: disable=broad-exception-caught
    return math.nan
  if stats is None:
    return math.nan
  # Buffer-assignment HBM arena avoids PJRT's legacy `temp_size_in_bytes`
  # double-counting TPU fragmentation; fall back when absent / 0.
  total_alloc = float(getattr(stats, 'total_allocation_bytes', 0) or 0)
  if total_alloc > 0.0:
    indefinite = float(getattr(stats, 'indefinite_allocations', 0) or 0)
    return max(0.0, total_alloc - indefinite) / _MB
  return float(getattr(stats, 'temp_size_in_bytes', math.nan)) / _MB


def _xla_bytes_gb(compiled) -> float:
  try:
    cost = compiled.cost_analysis()
  except Exception:  # pylint: disable=broad-exception-caught
    return math.nan
  if isinstance(cost, (list, tuple)):
    cost = cost[0] if cost else None
  if not cost:
    return math.nan
  return float(cost.get('bytes accessed', math.nan)) / 1e9


@jax.jit
def _leaf_err(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
  a = a.astype(jnp.float32)
  b = b.astype(jnp.float32)
  return jnp.max(jnp.abs(a - b)), jnp.max(jnp.abs(b))


def _leaf_rel(leaf_abs: float, leaf_ref: float) -> float:
  if math.isnan(leaf_abs) or math.isnan(leaf_ref):
    return math.nan
  if math.isinf(leaf_abs):
    return math.inf
  return leaf_abs / leaf_ref if leaf_ref > 0 else leaf_abs


def _errors_device(actual: Any, expected: Any) -> tuple[float, float]:
  """(max abs err, max per-leaf normwise rel err) over all leaves, in f32."""
  la, lb = jax.tree.leaves(actual), jax.tree.leaves(expected)
  if len(la) != len(lb) or any(x.shape != y.shape for x, y in zip(la, lb)):
    return math.inf, math.inf
  max_abs, max_rel = 0.0, 0.0
  for x, y in zip(la, lb):
    if x.size:
      e, r = jax.device_get(_leaf_err(x, y))
      e_f, r_f = float(e), float(r)
      if math.isnan(e_f) or math.isnan(r_f):
        return math.nan, math.nan
      max_abs = max(max_abs, e_f)
      max_rel = max(max_rel, _leaf_rel(e_f, r_f))
  return max_abs, max_rel


_HOST_BLOCK_ELEMS = 1 << 23  # 64 MB of float64 per block.


def _errors_host(actual: Any, expected: Any) -> tuple[float, float]:
  """Like `_errors_device` vs a host (float64) pytree, in row blocks."""
  la, lb = jax.tree.leaves(actual), jax.tree.leaves(expected)
  if len(la) != len(lb):
    return math.inf, math.inf
  lb_arrs = [np.asarray(y) for y in lb]
  if any(tuple(x.shape) != y.shape for x, y in zip(la, lb_arrs)):
    return math.inf, math.inf
  max_abs, max_rel = 0.0, 0.0
  for x, y in zip(la, lb_arrs):
    if not x.size:
      continue
    x2 = x.reshape(x.shape[0], -1) if x.ndim else x.reshape(1, 1)
    y2 = y.reshape(x2.shape)
    rows = max(1, _HOST_BLOCK_ELEMS // max(1, x2.shape[1]))
    leaf_abs, leaf_ref = 0.0, 0.0
    for r0 in range(0, x2.shape[0], rows):
      xb = np.asarray(jax.device_get(x2[r0 : r0 + rows]), np.float64)
      yb = np.asarray(y2[r0 : r0 + rows], np.float64)
      e_f = float(np.max(np.abs(xb - yb)))
      r_f = float(np.max(np.abs(yb)))
      if math.isnan(e_f) or math.isnan(r_f):
        return math.nan, math.nan
      leaf_abs = max(leaf_abs, e_f)
      leaf_ref = max(leaf_ref, r_f)
    max_abs = max(max_abs, leaf_abs)
    max_rel = max(max_rel, _leaf_rel(leaf_abs, leaf_ref))
  return max_abs, max_rel


def _make_fwdbwd(fn: Callable[..., Any], grad_argnums: tuple[int, ...]):
  """`(args, cotangent) -> (out, grads)` for `fn` w.r.t. `grad_argnums`."""

  def fwdbwd(args, cot):
    def partial_fn(*diff):
      full = list(args)
      for i, d in zip(grad_argnums, diff):
        full[i] = d
      return fn(*full)

    out, vjp = jax.vjp(partial_fn, *[args[i] for i in grad_argnums])
    return out, vjp(cot)

  return fwdbwd


def _cotangent(out: Any, key: jax.Array) -> Any:
  """Random f32-normal cotangent, cast to and sharded like each output leaf."""
  leaves, treedef = jax.tree.flatten(out)
  keys = jax.random.split(key, max(len(leaves), 1))
  cots = []
  for k, leaf in zip(keys, leaves):
    c = jax.random.normal(k, leaf.shape, jnp.float32).astype(leaf.dtype)
    cots.append(jax.device_put(c, leaf.sharding))
  return jax.tree.unflatten(treedef, cots)


TPU0_PLANE_RE = re.compile(r'^/device:TPU:0(\s|$)')


def _named(f: Callable[..., Any], name: str) -> Callable[..., Any]:
  """`f` under `__name__ = name` (the jitted module is `jit_<name>`)."""

  def wrapped(*xs):
    return f(*xs)

  wrapped.__name__ = wrapped.__qualname__ = name
  return wrapped


def tpu_profile_options() -> Any:
  """`jax.profiler.ProfileOptions` capturing device XLA events only."""
  options = jax.profiler.ProfileOptions()
  options.python_tracer_level = 0
  options.host_tracer_level = 0
  if jax.default_backend() == 'tpu':
    options.advanced_configuration = {
        'tpu_trace_mode': 'TRACE_ONLY_XLA',
        'tpu_perf_counters': False,
    }
  return options


def load_profile(session: Any, log_dir: str) -> Any | None:
  """Loads `ProfileData` from an exited trace session or its `log_dir`."""
  data = getattr(session, 'profile_data', None)
  if data is not None:
    return data
  paths = sorted(
      glob.glob(os.path.join(log_dir, '**', '*.xplane.pb'), recursive=True)
  )
  return jax.profiler.ProfileData.from_file(paths[-1]) if paths else None


def event_stat(event: Any, names: tuple[str, ...]) -> str:
  """First non-None stat string on `event` whose key is in `names`."""
  try:
    for key, value in event.stats:
      if key in names and value is not None:
        return str(value)
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return ''


def module_times(
    data: Any,
    tags: Sequence[str],
    op_durations: dict[str, dict[str, list[float]]] | None = None,
    call_order: Sequence[str] | None = None,
) -> dict[str, tuple[list[float], list[float]]]:
  """Per tag: (module durations ms, in-module op-busy ms) on TPU 0.

  Op-busy time is the length of the union of the `XLA Ops` intervals inside
  each module event. Module events are attributed by position in
  `call_order` when given and the number of tagged module events equals its
  length (XLA may reuse one executable, and its module name, for two
  programs with identical HLO), else by the tag in the event name.

  Args:
    data: A `jax.profiler.ProfileData`.
    tags: Substrings identifying each program's `XLA Modules` event names (no
      tag may be a substring of another's module name).
    op_durations: If given, filled with `{tag: {op: [ms per call, ...]}}` (op =
      event name, plus its `long_name` / `tf_op` stat if any).
    call_order: The tag of every traced call, in issue order.

  Returns:
    `{tag: (durations, busy)}`, one entry per traced call, in call order.
  """
  out: dict[str, tuple[list[float], list[float]]] = {t: ([], []) for t in tags}
  for plane in data.planes:
    if not TPU0_PLANE_RE.match(str(plane.name)):
      continue
    modules: list[tuple[float, float, str]] = []
    ops: list[tuple[float, float, Any]] = []
    for line in plane.lines:
      if line.name == 'XLA Modules':
        for ev in line.events:
          modules.append((float(ev.start_ns), float(ev.end_ns), str(ev.name)))
      elif line.name == 'XLA Ops':
        for ev in line.events:
          ops.append((float(ev.start_ns), float(ev.duration_ns), ev))
    modules.sort()
    ops.sort(key=lambda o: o[0])
    starts = [o[0] for o in ops]
    tagged = [
        (lo, hi, tag)
        for lo, hi, name in modules
        if (tag := next((t for t in tags if t in name), None)) is not None
    ]
    if call_order is not None and len(call_order) == len(tagged):
      tagged = [(lo, hi, t) for (lo, hi, _), t in zip(tagged, call_order)]
    elif call_order is not None:
      print(
          f'[op_bench] {len(tagged)} tagged module events for'
          f' {len(call_order)} calls; attributing by module name'
      )
    for lo, hi, tag in tagged:
      # Union of the op intervals: nested ops (a `while` and its body ops)
      # and overlapping async ops are counted once.
      i = bisect.bisect_left(starts, lo)
      busy, cover_end = 0.0, lo
      per_op: dict[str, float] = collections.defaultdict(float)
      while i < len(ops) and ops[i][0] < hi:
        start, end = ops[i][0], min(ops[i][0] + ops[i][1], hi)
        if end > cover_end:
          busy += end - max(start, cover_end)
          cover_end = end
        if op_durations is not None:
          ev = ops[i][2]
          detail = event_stat(ev, ('long_name', 'tf_op', 'tf_op_name'))
          per_op[f'{ev.name} {detail}'.strip()] += ops[i][1] / 1e6
        i += 1
      if op_durations is not None:
        for name, ms in per_op.items():
          op_durations.setdefault(tag, {}).setdefault(name, []).append(ms)
      out[tag][0].append((hi - lo) / 1e6)
      out[tag][1].append(busy / 1e6)
    break
  return out


@dataclasses.dataclass
class _Program:
  tag: str
  call: Callable[[], Any]
  label: str = ''
  ms: float = math.nan
  busy_ms: float = math.nan
  wall_ms: float = math.nan


def _time_programs(
    programs: Sequence[_Program], warmup: int, iters: int
) -> None:
  """Fills `ms` / `busy_ms` / `wall_ms` of every program (interleaved)."""
  for _ in range(warmup):
    for p in programs:
      jax.block_until_ready(p.call())
  walls: dict[str, list[float]] = {p.tag: [] for p in programs}
  on_tpu = jax.default_backend() == 'tpu'
  with tempfile.TemporaryDirectory() as log_dir:
    session = (
        jax.profiler.trace(log_dir, profiler_options=tpu_profile_options())
        if on_tpu
        else contextlib.nullcontext()
    )
    with session as s:
      for _ in range(iters):
        for p in programs:
          t0 = time.perf_counter()
          jax.block_until_ready(p.call())
          walls[p.tag].append((time.perf_counter() - t0) * 1e3)
    data = load_profile(s, log_dir) if on_tpu else None
  top = int(os.environ.get('OP_BENCH_TOP_OPS', '0') or 0)
  op_ms: dict[str, dict[str, list[float]]] | None = {} if top > 0 else None
  order = [p.tag for p in programs] * iters
  times = (
      module_times(data, [p.tag for p in programs], op_ms, order)
      if data
      else {}
  )
  for p in programs:
    if op_ms and p.tag in op_ms:
      ranked = sorted(
          ((statistics.median(v), len(v), k) for k, v in op_ms[p.tag].items()),
          reverse=True,
      )[:top]
      lines = '\n'.join(
          f'    {ms:9.4f} ms  x{n:<3d} {name[:240]}' for ms, n, name in ranked
      )
      print(f'[op_bench] top ops of {p.label or p.tag} (ms/call):\n{lines}')
  for p in programs:
    p.wall_ms = statistics.median(walls[p.tag])
    durations, busy = times.get(p.tag, ([], []))
    if durations:
      p.ms = statistics.median(durations)
      p.busy_ms = statistics.median(busy)
    elif not on_tpu:
      p.ms = p.wall_ms
    if on_tpu and len(durations) != iters:
      print(
          f'[op_bench] {p.tag}: {len(durations)} traced module calls,'
          f' expected {iters}'
      )


def _kernel_ms(row: Row, kind: str) -> float:
  """`<kind>_busy_ms` if measured (TPU), else `<kind>_ms`."""
  busy = getattr(row, f'{kind}_busy_ms')
  return busy if not math.isnan(busy) else getattr(row, f'{kind}_ms')


def _short_error(e: BaseException) -> str:
  msg = f'{type(e).__name__}: {e}'.replace('\n', ' ')
  return msg[:200]


def _env_options(name: str) -> dict[str, Any] | None:
  value = os.environ.get(name, '').strip()
  return json.loads(value) if value else None


def _has_cross_program_prefetch(compiled: Any) -> bool | None:
  try:
    return 'cross_program_prefetch' in compiled.as_text()
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _variants(
    impls: Sequence[Impl],
) -> list[tuple[str, Impl, dict[str, Any] | None]]:
  """`(row name, impl, compiler options)` per measured program pair.

  `OP_BENCH_COMPILER_OPTIONS` (JSON) applies to every compile;
  `OP_BENCH_AB_COMPILER_OPTIONS` (JSON) adds a twin row `<impl>+<suffix>` per
  impl compiled with those options merged on top, measured in the same
  interleaved trace (suffix: `OP_BENCH_AB_NAME`, default `ab`).

  Args:
    impls: The case's impls.

  Returns:
    One entry per row to measure: the impls, then their A/B twins if any.
  """
  base = _env_options('OP_BENCH_COMPILER_OPTIONS')
  ab = _env_options('OP_BENCH_AB_COMPILER_OPTIONS')
  out = [(impl.name, impl, base) for impl in impls]
  if ab is not None:
    suffix = os.environ.get('OP_BENCH_AB_NAME', 'ab')
    out += [
        (f'{impl.name}+{suffix}', impl, {**(base or {}), **ab})
        for impl in impls
    ]
  return out


def run_case(case: OpCase, *, warmup: int = 3, iters: int = 20) -> list[Row]:
  """Measures every impl of `case` (see module docstring)."""
  key = jax.random.key(0)
  args_key, cot_key, inv_key = jax.random.split(key, 3)
  args = tuple(case.make_args(args_key))
  jax.block_until_ready(args)
  variants = _variants(case.impls)
  rows = {name: Row(case.op, case.label, name) for name, _, _ in variants}
  peak = peak_hbm_bw()
  in_bytes = _shard_bytes(args)

  floor_x = put(jnp.ones((8, 128), jnp.bfloat16), case.mesh)
  floor_fn = (
      jax.jit(_named(lambda x: x * 2, 'opbench_floor_end'))
      .lower(floor_x)
      .compile()
  )
  floor = _Program('opbench_floor_end', lambda: floor_fn(floor_x))
  programs: list[_Program] = [floor]
  fwd_prog: dict[str, _Program] = {}
  bwd_prog: dict[str, _Program] = {}

  ref = None
  if case.reference is not None:
    try:
      ref = case.reference(*jax.device_get(args))
    except Exception as e:  # pylint: disable=broad-exception-caught
      traceback.print_exc()
      print(f'[op_bench] {case.op}/{case.label}: reference failed: {e}')
  # zero_tim first: other impls' outputs are compared on device as soon as
  # they exist and then dropped; only zero_tim's stay resident.
  order = sorted(variants, key=lambda v: v[0] != ZERO_TIM)
  zt_out = zt_grads = None
  cot = None
  mesh_ctx = case.mesh if case.mesh is not None else contextlib.nullcontext()
  for k, (name, impl, options) in enumerate(order):
    row = rows[name]
    try:
      tag = f'opbench_i{k}_fwd_end'
      with mesh_ctx:
        fwd = jax.jit(_named(impl.fn, tag)).lower(*args).compile(options)
      row.fwd_xprefetch = _has_cross_program_prefetch(fwd)
      row.fwd_temp_mb = _memory(fwd)
      row.xla_fwd_gb = _xla_bytes_gb(fwd)
      out = fwd(*args)
      jax.block_until_ready(out)
      row.fwd_io_mb = (in_bytes + _shard_bytes(out)) / _MB
      if name == ZERO_TIM:
        zt_out = out
      if zt_out is not None:
        row.fwd_max_abs, row.fwd_max_rel = _errors_device(out, zt_out)
      if ref is not None:
        row.ref_max_abs, row.ref_max_rel = _errors_host(out, ref)
      fwd_prog[name] = _Program(
          tag, lambda f=fwd: f(*args), f'{case.op}/{case.label}/{name} fwd'
      )
      if case.grad_argnums:
        if cot is None:
          cot = _cotangent(out, cot_key)
        del out
        tag = f'opbench_i{k}_fwdbwd_end'
        fwdbwd = _named(_make_fwdbwd(impl.fn, case.grad_argnums), tag)
        with mesh_ctx:
          fb = jax.jit(fwdbwd).lower(args, cot).compile(options)
        row.fwdbwd_xprefetch = _has_cross_program_prefetch(fb)
        row.fwdbwd_temp_mb = _memory(fb)
        row.xla_fwdbwd_gb = _xla_bytes_gb(fb)
        res = fb(args, cot)
        jax.block_until_ready(res)
        row.fwdbwd_io_mb = (
            in_bytes + _shard_bytes(cot) + _shard_bytes(res)
        ) / _MB
        if name == ZERO_TIM:
          zt_grads = res[1]
        if zt_grads is not None:
          row.bwd_max_abs, row.bwd_max_rel = _errors_device(res[1], zt_grads)
        del res
        bwd_prog[name] = _Program(
            tag,
            lambda f=fb: f(args, cot),
            f'{case.op}/{case.label}/{name} fwd+bwd',
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
      row.error = _short_error(e)
      traceback.print_exc()
  del zt_out, zt_grads

  programs += list(fwd_prog.values()) + list(bwd_prog.values())
  _time_programs(programs, warmup, iters)
  for name, _, _ in variants:
    row = rows[name]
    row.floor_ms = floor.ms
    if name in fwd_prog:
      p = fwd_prog[name]
      row.fwd_ms, row.fwd_busy_ms, row.fwd_wall_ms = p.ms, p.busy_ms, p.wall_ms
    if name in bwd_prog:
      p = bwd_prog[name]
      row.fwdbwd_ms, row.fwdbwd_busy_ms, row.fwdbwd_wall_ms = (
          p.ms,
          p.busy_ms,
          p.wall_ms,
      )
  del programs, fwd_prog, bwd_prog

  for name, impl, options in variants:
    row = rows[name]
    if peak:
      fwd_t, fwdbwd_t = _kernel_ms(row, 'fwd'), _kernel_ms(row, 'fwdbwd')
      if fwd_t > 0:
        row.fwd_bw_pct = 100.0 * row.fwd_io_mb * _MB / (fwd_t * 1e-3 * peak)
      if fwdbwd_t > 0:
        row.fwdbwd_bw_pct = (
            100.0 * row.fwdbwd_io_mb * _MB / (fwdbwd_t * 1e-3 * peak)
        )
    if case.invariance is not None and not row.error and name == impl.name:
      try:
        row.invariance = dict(case.invariance(impl.fn, inv_key))
      except Exception as e:  # pylint: disable=broad-exception-caught
        traceback.print_exc()
        row.invariance = {'error': False}
        row.error = row.error or f'invariance: {_short_error(e)}'
  return [rows[name] for name, _, _ in variants]


# ----------------------------------------------------------------------------
# Reporting.
# ----------------------------------------------------------------------------


def _f(x: float, fmt: str = '.3f') -> str:
  if x is None or (isinstance(x, float) and math.isnan(x)):
    return '-'
  return format(x, fmt)


def _xpp(r: Row) -> str:
  flags = ('f' if r.fwd_xprefetch else '') + ('b' if r.fwdbwd_xprefetch else '')
  return flags or '-'


LEGEND = (
    'Device ms per call from the profiler (TPU 0): `ms` = whole module (incl.'
    ' a ~10-40 us per-program overhead that is not constant, so `ms`'
    ' differences below ~30 us are noise, e.g. a fwd+bwd module shorter than'
    ' its fwd), `busy` = union of in-module XLA Ops (kernel signal; `vs zt`'
    ' and BW% use it), `wall` = blocking dispatch, `floor` = `ms` of a'
    ' trivial program. `vs zt` = zero_tim busy / impl busy (> 1: faster than'
    ' zero_tim; `≈` when both are < 10 us). `xpp`: compiled fwd (f) / fwd+bwd'
    ' (b) program has an XLA cross-program prefetch, whose DMA has no XLA Ops'
    ' event (busy can undercount; BW% > 100 marked `!`).'
)


def _bw(pct: float) -> str:
  """BW%, with `!` above 100% (busy misses un-traced DMA, see format_table)."""
  return _f(pct, '.1f') + ('!' if pct > 100.0 else '')


# Below this busy time (both sides) a ratio is profiler-resolution noise.
_RATIO_MIN_MS = 0.01


def _speedup(base: float, x: float) -> str:
  if math.isnan(base) or math.isnan(x) or x <= 0:
    return '-'
  if max(base, x) < _RATIO_MIN_MS:
    return '≈'
  return f'{base / x:.2f}x'


def format_table(
    rows: Sequence[Row], notes: dict[tuple[str, str], str] | None = None
) -> str:
  """Markdown, one table per op.

  Times are profiler device ms (`ms`, `busy`) and host wall ms per call, see
  the module docstring; `floor` is the trivial-program `ms`. The module time
  `ms` carries a per-program device overhead of ~10-40 us that is not
  constant across programs, so the kernel comparisons use `busy`: `vs zt` =
  zero_tim busy / impl busy (> 1: faster than zero_tim), and BW% = I/O bytes
  / busy (both fall back to `ms` off TPU). A BW% above 100 (marked `!`)
  means busy missed device work that has no `XLA Ops` event (e.g. XLA's
  cross-program prefetch of a weight at program start); read `ms` there.

  Args:
    rows: The rows.
    notes: Optional `(op, label) -> note`, printed under each op's table.

  Returns:
    The markdown.
  """
  out = []
  notes = notes or {}
  ops = list(dict.fromkeys(r.op for r in rows))
  for op in ops:
    op_rows = [r for r in rows if r.op == op]
    zt = {r.label: r for r in op_rows if r.impl == ZERO_TIM}
    out.append(f'### {op}\n')
    out.append(
        '| label | impl | xpp | floor | fwd ms | fwd busy | fwd wall |'
        ' fwd vs zt | fwd BW% | fwd temp MB | f+b ms | f+b busy | f+b wall |'
        ' f+b vs zt | f+b BW% | f+b temp MB | fwd err vs zt (abs/rel) |'
        ' grad err vs zt (abs/rel) | fwd err vs f64 (abs/rel) | invariance |'
        ' error |'
    )
    out.append('|' + '---|' * 21)
    for r in op_rows:
      base = zt.get(r.label)
      vs = {
          k: _speedup(_kernel_ms(base, k), _kernel_ms(r, k)) if base else '-'
          for k in ('fwd', 'fwdbwd')
      }
      inv = ', '.join(
          f'{k}={"Y" if v else "N"}' for k, v in sorted(r.invariance.items())
      )
      out.append(
          f'| {r.label} | {r.impl} | {_xpp(r)} | {_f(r.floor_ms)} |'
          f' {_f(r.fwd_ms)} |'
          f' {_f(r.fwd_busy_ms)} | {_f(r.fwd_wall_ms)} |'
          f' {vs["fwd"]} |'
          f' {_bw(r.fwd_bw_pct)} | {_f(r.fwd_temp_mb, ".1f")} |'
          f' {_f(r.fwdbwd_ms)} | {_f(r.fwdbwd_busy_ms)} |'
          f' {_f(r.fwdbwd_wall_ms)} |'
          f' {vs["fwdbwd"]} |'
          f' {_bw(r.fwdbwd_bw_pct)} | {_f(r.fwdbwd_temp_mb, ".1f")} |'
          f' {_f(r.fwd_max_abs, ".2e")}/{_f(r.fwd_max_rel, ".2e")} |'
          f' {_f(r.bwd_max_abs, ".2e")}/{_f(r.bwd_max_rel, ".2e")} |'
          f' {_f(r.ref_max_abs, ".2e")}/{_f(r.ref_max_rel, ".2e")} |'
          f' {inv or "-"} | {r.error or ""} |'
      )
    op_notes = list(
        dict.fromkeys(n for (o, _), n in notes.items() if o == op and n)
    )
    if op_notes:
      out.append('')
      out.extend(f'* {n}' for n in op_notes)
    out.append('')
  return '\n'.join(out)


def run_cases(
    cases: Sequence[OpCase],
    *,
    warmup: int = 3,
    iters: int = 20,
    log: Callable[[str], None] = print,
) -> list[Row]:
  """`run_case` over `cases`, logging each case's table as it finishes."""
  rows: list[Row] = []
  for case in cases:
    t0 = time.perf_counter()
    case_rows = run_case(case, warmup=warmup, iters=iters)
    rows.extend(case_rows)
    log(
        f'[op_bench] {case.op}/{case.label} done in'
        f' {time.perf_counter() - t0:.1f}s\n'
        f'{format_table(case_rows, case_notes([case]))}'
    )
  return rows


def case_notes(cases: Sequence[OpCase]) -> dict[tuple[str, str], str]:
  return {(c.op, c.label): c.note for c in cases if c.note}
