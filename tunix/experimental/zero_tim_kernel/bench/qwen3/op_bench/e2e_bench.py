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

"""End-to-end Qwen3 programs: Zero-TIM vs stock XLA vs stock + barriers.

Three programs (the bench's own builders in `qwen3_model_canon`):

* prefill: `score_sequence_prefill_body` (cacheless scoring, logprobs of every
  next token) at `[B, T]`;
* decode: `kv_cached_decode_step`, one KV-cached greedy step at batch `B` over a
  `S`-slot cache (cache donated, so the step does not copy it);
* fwdbwd: `score_sequence_fwd_bwd_body` (mean token NLL, parameter gradients and
  their global norm) at `[B, T]`.

Each runs, in one process and interleaved round-robin, for the variants

* `zero_tim`: `Qwen3Canon` with `CanonKernelConfig.all_enabled()` (and the
  canonical log-softmax);
* `xla`: the stock `tunix.models.qwen3.model.Qwen3` (the model
  `qwen3_canon_benchmark` compares against);
* `xla_barrier`: `ScopedStockQwen3(barrier=True)`, the stock forward op by op
  (the same module calls / math as `Qwen3.__call__`) with
  `lax.optimization_barrier` on every Zero-TIM op boundary, which forbids XLA
  fusion across them (forward and, through the barrier's JVP / transpose
  rules, backward);
* `xla_scoped`: `ScopedStockQwen3(barrier=False)`, the same forward without
  barriers. It only adds the `qwen3_model_canon.op_scope` names, so its
  optimized HLO equals `xla`'s up to metadata (checked: `hlo_eq_xla`); it is
  the variant whose profile attributes `xla`'s device time per op.

`xla_barrier / xla` is the XLA cross-op fusion gain at Zero-TIM's op
boundaries, `zero_tim / xla_barrier` the Pallas-kernel vs XLA-kernel gap at
equal boundaries (barriers block fusion, not XLA's async weight prefetch
across ops). Every variant runs under the bench's `CANON_COMPILER_OPTIONS`
(`xla_allow_excess_precision=False`). All variants share one set of random
fan-in-scaled weights (`qwen3_model_canon.init_non_zero_mlp_weights`), so
logits are near-uniform and a greedy decode token can flip on bf16-level
differences (the `token match %` column).

Timing: each variant's program is AOT compiled once (`lower().compile()`;
its HBM numbers come from that executable), warmed up, then sampled
round-robin across variants; a sample is `inner` back-to-back calls (async
dispatch overlaps the host with the device) divided by `inner`, the reported
value is the median sample. On TPU one `jax.profiler` trace per (program,
variant) is captured and its `XLA Ops` self time on TPU 0 is summed per
`OP_<op>` scope of the HLO `op_name` (and split into forward / backward by
`transpose(`).
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
import contextlib
import dataclasses
import math
import os
import re
import statistics
import time
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_canon_benchmark as bench
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as qwen3_canon
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib
from tunix.models import reference_attention as reference_attention_lib
from tunix.models.qwen3 import model as qwen3_stock

P = jax.sharding.PartitionSpec
op_scope = qwen3_canon.op_scope

ZERO_TIM = 'zero_tim'
XLA = 'xla'
XLA_BARRIER = 'xla_barrier'
XLA_SCOPED = 'xla_scoped'
# Compile / round-robin order. `xla_scoped` precedes `xla`: their HLO is the
# same up to metadata, and if the TPU runtime's compilation cache hands `xla`
# the executable it already built for `xla_scoped`, that executable carries the
# op scopes (see `_share_profile`).
VARIANTS: tuple[str, ...] = (ZERO_TIM, XLA_SCOPED, XLA, XLA_BARRIER)
# Variants whose profile is attributed per op in the scope table (`xla` has
# no op scopes; its per-op split is `xla_scoped`'s, the same HLO). Every
# variant is traced for its device time per call.
PROFILED_VARIANTS: tuple[str, ...] = (ZERO_TIM, XLA_BARRIER, XLA_SCOPED)

PREFILL = 'prefill'
DECODE = 'decode'
FWDBWD = 'fwdbwd'

OTHER_SCOPE = 'other'
_SCOPE_RE = re.compile(re.escape(qwen3_canon.OP_SCOPE_PREFIX) + r'([a-z_]+)')

chip_peaks = op_bench_lib.chip_peaks


# ---------------------------------------------------------------------------
# Variant (c): the stock forward with op scopes and optimization barriers.
# ---------------------------------------------------------------------------


class ScopedStockQwen3(nnx.Module):
  """Stock `Qwen3.__call__`, op by op, with op scopes and optional barriers.

  Holds (does not copy) a stock `Qwen3` and replays its forward with the same
  module calls in the same order -- `Embedder.encode`, `RMSNorm`,
  `Einsum` q/k/v, `q_norm` / `k_norm`, `apply_rope`, the KV-cache update,
  `reference_attention`, `o_proj`, the residual adds, `MLP` gate / up /
  `silu` / down, `final_norm`, `compute_final_logits` -- so its math is the
  stock math (with `barrier=False` the optimized HLO is the stock HLO up to
  metadata). Each op runs under `qwen3_model_canon.op_scope(<op>)`. With
  `barrier=True` the outputs of every op that ends at a Zero-TIM kernel
  boundary pass through `lax.optimization_barrier`, so XLA can fuse within an
  op but not across ops. Zero-TIM's `use_canon_norm_matmul` computes the
  input / post-attention RMSNorm inside the QKV / gate-up kernel; with
  `fuse_attn_norm` / `fuse_mlp_norm` set (as for `all_enabled` at Qwen3-8B)
  there is no barrier between the norm and its projection either.

  Only the stock model's default configuration is replayed: dense MLP,
  reference (non-flash) attention, `RematConfig.NONE`.
  """

  def __init__(
      self,
      stock: qwen3_stock.Qwen3,
      *,
      barrier: bool,
      fuse_attn_norm: bool = False,
      fuse_mlp_norm: bool = False,
  ):
    cfg = stock.config
    if cfg.num_experts is not None:
      raise ValueError('ScopedStockQwen3 replays the dense MLP only')
    if cfg.use_flash_attention:
      raise ValueError('ScopedStockQwen3 replays reference attention only')
    if cfg.remat_config not in (
        qwen3_stock.RematConfig.NONE,
        qwen3_stock.RematConfig.NONE.value,
    ):
      raise ValueError('ScopedStockQwen3 replays RematConfig.NONE only')
    self.stock = stock
    self.config = cfg
    self.barrier = barrier
    self.fuse_attn_norm = fuse_attn_norm
    self.fuse_mlp_norm = fuse_mlp_norm

  def init_cache(
      self, batch_size: int, cache_size: int, dtype: jnp.dtype
  ) -> qwen3_stock.Cache:
    return self.stock.init_cache(batch_size, cache_size, dtype)

  def _fence(self, *xs: Any) -> Any:
    """`lax.optimization_barrier` over `xs` when `barrier` is set."""
    if self.barrier:
      xs = tuple(jax.lax.optimization_barrier(xs))
    return xs[0] if len(xs) == 1 else xs

  def __call__(
      self,
      input_tokens: jax.Array,  # [B, L]
      positions: jax.Array,  # [B, L]
      cache: qwen3_stock.Cache | None,
      attention_mask: jax.Array,  # [B, L, L']
  ) -> tuple[jax.Array, qwen3_stock.Cache | None]:
    m = self.stock
    shd = self.config.shd_config
    new_cache: qwen3_stock.Cache | None = None if cache is None else {}
    with op_scope(qwen3_canon.OP_EMBED):
      x = self._fence(m.embedder.encode(input_tokens))

    for i, layer in enumerate(m.layers):
      layer_name = f'layer_{i}'
      layer_cache = cache[layer_name] if cache else None
      attn = layer.attn
      mlp = layer.mlp
      seq_len = x.shape[1]

      with op_scope(qwen3_canon.OP_INPUT_NORM):
        h = layer.input_layernorm(x)
        if not self.fuse_attn_norm:
          h = self._fence(h)
      with op_scope(qwen3_canon.OP_QKV_PROJ):
        q, k, v = self._fence(attn.q_proj(h), attn.k_proj(h), attn.v_proj(h))
      with op_scope(qwen3_canon.OP_QK_NORM_ROPE):
        q = shard_act(attn.q_norm(q), shd.act_btnh)
        k = shard_act(attn.k_norm(k), shd.act_btnh)
        v = shard_act(v, shd.act_btnh)
        q = qwen3_stock.apply_rope(
            q,
            positions,
            head_dim=attn.head_dim,
            rope_theta=self.config.rope_theta,
        )
        k = qwen3_stock.apply_rope(
            k,
            positions,
            head_dim=attn.head_dim,
            rope_theta=self.config.rope_theta,
        )
        q, k, v = self._fence(q, k, v)
      with op_scope(qwen3_canon.OP_ATTENTION):
        if layer_cache is not None:
          end_index = layer_cache['end_index'][0]
          slice_indices = (0, end_index % layer_cache['v'].shape[1], 0, 0)
          v = jax.lax.dynamic_update_slice(layer_cache['v'], v, slice_indices)
          k = jax.lax.dynamic_update_slice(layer_cache['k'], k, slice_indices)
        qkv = reference_attention_lib.reference_attention(
            q,
            k,
            v,
            scale=attn.scale,
            attn_mask=attention_mask,
            segment_ids=None,
            mask_value=qwen3_stock.K_MASK,
        )
        qkv = self._fence(qkv)
      with op_scope(qwen3_canon.OP_O_PROJ):
        attn_out = self._fence(shard_act(attn.o_proj(qkv), shd.act_btd))
      with op_scope(qwen3_canon.OP_RESIDUAL):
        x = self._fence(attn_out + x)
      with op_scope(qwen3_canon.OP_POST_NORM):
        h = layer.post_attention_layernorm(x)
        if not self.fuse_mlp_norm:
          h = self._fence(h)
      with op_scope(qwen3_canon.OP_GATE_UP_SWIGLU):
        act = nnx.silu(mlp.gate_proj(h)) * mlp.up_proj(h)
        act = self._fence(shard_act(act, shd.act_btf))
      with op_scope(qwen3_canon.OP_DOWN_PROJ):
        down = self._fence(mlp.down_proj(act))
      with op_scope(qwen3_canon.OP_RESIDUAL):
        x = self._fence(x + down)

      if new_cache is not None and layer_cache is not None:
        new_cache[layer_name] = {
            'v': v,
            'k': k,
            'end_index': layer_cache['end_index'] + seq_len,
        }

    with op_scope(qwen3_canon.OP_FINAL_NORM):
      x = self._fence(m.final_norm(x))
    with op_scope(qwen3_canon.OP_LM_HEAD):
      # Match `Qwen3Canon.compute_final_logits` (A1): fence on the raw bf16
      # logits before the f32 upcast so `xla_barrier` does not materialize an
      # extra 2x f32 `[B, T, V/TP]` boundary that neither `xla` nor `zero_tim`
      # pays, while keeping `xla_scoped` HLO identical to stock `Qwen3`.
      raw_logits = (
          m.embedder.decode(x)
          if self.config.use_tied_embedding
          else m.lm_head(x)
      )
      raw_logits = self._fence(raw_logits)
    logits = jnp.astype(raw_logits, jnp.float32)
    return logits, new_cache


def shard_act(x: jax.Array, spec: Any) -> jax.Array:
  """The stock model's activation sharding constraint (`qwen3_stock.shard`)."""
  return qwen3_stock.shard(x, spec)


def zero_tim_norm_fusion(canon: qwen3_canon.Qwen3Canon) -> tuple[bool, bool]:
  """`(fuse_attn_norm, fuse_mlp_norm)` as `CanonDecoderLayer.block` decides."""
  cc = canon.canon_config
  fuse = (
      cc.use_canon_norm_matmul
      and cc.use_canon_rmsnorm
      and canonical_vjp.norm_matmul_admits(
          int(canon.config.embed_dim), canon.contract
      )
  )
  return (
      bool(fuse and cc.use_canon_qkv_proj),
      bool(fuse and cc.use_canon_mlp_proj),
  )


# ---------------------------------------------------------------------------
# Programs.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Program:
  """One e2e program: `kind` in (PREFILL, DECODE, FWDBWD).

  `seq` is the sequence length `T` (prefill / fwdbwd) or the KV-cache length
  `S` (decode, where every step attends over all `S` slots).
  """

  kind: str
  batch: int
  seq: int

  @property
  def label(self) -> str:
    axis = 'S' if self.kind == DECODE else 'T'
    return f'{self.kind}_{axis}{self.seq}_B{self.batch}'

  @property
  def rows(self) -> int:
    """`M`: token rows through every dense op."""
    return self.batch if self.kind == DECODE else self.batch * self.seq


PREFILL_PROGRAMS: tuple[Program, ...] = (
    Program(PREFILL, 1, 1024),
    Program(PREFILL, 4, 1024),
    Program(PREFILL, 16, 1024),
    Program(PREFILL, 1, 4096),
    Program(PREFILL, 4, 4096),
)
DECODE_PROGRAMS: tuple[Program, ...] = tuple(
    Program(DECODE, b, 1024) for b in (1, 8, 32, 128)
)
FWDBWD_PROGRAMS: tuple[Program, ...] = (Program(FWDBWD, 4, 1024),)
ALL_PROGRAMS: tuple[Program, ...] = (
    PREFILL_PROGRAMS + DECODE_PROGRAMS + FWDBWD_PROGRAMS
)


@dataclasses.dataclass
class Variant:
  """A model flattened once (`nnx.split` + leaves) for cheap dispatch."""

  name: str
  graphdef: Any
  treedef: Any
  leaves: list[jax.Array]
  use_canon_logsoftmax: bool
  config: qwen3_stock.ModelConfig


def make_variant(
    name: str,
    model: nnx.Module,
    *,
    config: qwen3_stock.ModelConfig,
    use_canon_logsoftmax: bool,
) -> Variant:
  graphdef, state = nnx.split(model)
  leaves, treedef = jax.tree.flatten(state)
  return Variant(
      name=name,
      graphdef=graphdef,
      treedef=treedef,
      leaves=leaves,
      use_canon_logsoftmax=use_canon_logsoftmax,
      config=config,
  )


def _merge(variant: Variant, leaves: Sequence[jax.Array]) -> Any:
  state = jax.tree.unflatten(variant.treedef, leaves)
  return nnx.merge(variant.graphdef, state)


def make_program_fn(program: Program, variant: Variant):
  """The jitted program of `variant` (not yet lowered).

  Args:
    program: The program.
    variant: The model variant.

  Returns:
    `jax.jit(fn)` with `fn(leaves, tokens)` (prefill / fwdbwd) or `fn(leaves,
    cache, tokens)` (decode, `cache` donated). The HLO module is named
    `jit_e2e_<program>_<variant>`.
  """
  cls = variant.use_canon_logsoftmax
  donate: tuple[int, ...] = ()
  if program.kind == PREFILL:

    def fn(leaves, tokens):
      model = _merge(variant, leaves)
      return qwen3_canon.score_sequence_prefill_body(
          model, tokens, use_canon_logsoftmax=cls
      )

  elif program.kind == FWDBWD:

    def fn(leaves, tokens):
      model = _merge(variant, leaves)
      return qwen3_canon.score_sequence_fwd_bwd_body(
          model, tokens, use_canon_logsoftmax=cls
      )

  elif program.kind == DECODE:

    def fn(leaves, cache, tokens):
      model = _merge(variant, leaves)
      return qwen3_canon.kv_cached_decode_step(
          model, cache, tokens, use_canon_logsoftmax=cls
      )

    donate = (1,)
  else:
    raise ValueError(f'unknown program kind {program.kind!r}')
  fn.__name__ = fn.__qualname__ = f'e2e_{program.label}_{variant.name}'
  return jax.jit(
      fn,
      donate_argnums=donate,
      compiler_options=qwen3_canon.CANON_COMPILER_OPTIONS,
  )


def make_decode_cache(
    config: qwen3_stock.ModelConfig,
    batch: int,
    cache_size: int,
    *,
    mesh: jax.sharding.Mesh | None,
    seed: int = 7,
) -> qwen3_stock.Cache:
  """A full `cache_size`-slot cache of random K/V; the next slot is the last.

  `end_index = cache_size - 1`: the step writes slot `S-1` and attends over
  all `S` slots. Identical for every call with the same arguments, so every
  variant starts from the same cache.

  Args:
    config: Model config (layers, kv heads, head dim, dtype).
    batch: Batch size `B`.
    cache_size: Slots `S`.
    mesh: TP mesh (`None` for unsharded).
    seed: PRNG seed.

  Returns:
    `{'layer_<i>': {'k', 'v': [B, S, N_kv, H], 'end_index': [B]}}`.
  """
  shape = (batch, cache_size, config.num_kv_heads, config.head_dim)
  kv_sharding = None
  if mesh is not None and jax.default_backend() != 'cpu':
    kv_sharding = jax.sharding.NamedSharding(mesh, P(None, None, 'tp', None))

  def gen(key):
    return jax.random.normal(key, shape, jnp.float32).astype(config.dtype)

  gen_jit = jax.jit(gen, out_shardings=kv_sharding)
  key = jax.random.PRNGKey(seed)
  cache = {}
  for i in range(config.num_layers):
    key, k_key, v_key = jax.random.split(key, 3)
    cache[f'layer_{i}'] = {
        'k': gen_jit(k_key),
        'v': gen_jit(v_key),
        'end_index': jnp.full((batch,), cache_size - 1, jnp.int32),
    }
  return cache


# ---------------------------------------------------------------------------
# HLO analysis.
# ---------------------------------------------------------------------------

_INSTR_RE = re.compile(r'^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.*)$')
_OPNAME_RE = re.compile(r'op_name="([^"]*)"')
_COMP_RE = re.compile(r'^\s*(?:ENTRY\s+)?%?([\w.\-]+)\s*(?:\(|\{)')
_CALLS_RE = re.compile(r'calls=%?([\w.\-]+)')
_METADATA_RE = re.compile(r',?\s*metadata=\{[^}]*\}')


def scope_of(op_name: str) -> str:
  """Innermost `OP_<op>` scope of an HLO `op_name` (`OTHER_SCOPE` if none)."""
  found = _SCOPE_RE.findall(op_name)
  return found[-1] if found else OTHER_SCOPE


def is_backward(op_name: str) -> bool:
  """Whether `op_name` is in a transposed (backward) trace."""
  return 'transpose(' in op_name


_OPERAND_RE = re.compile(r'%([\w.\-]+)')


def hlo_op_names(hlo_text: str, *, max_hops: int = 4) -> dict[str, str]:
  """Instruction name -> `op_name` of the model op it serves.

  An instruction whose own metadata `op_name` carries an `OP_<op>` scope keeps
  it. Instructions the compiler inserted without one inherit a scoped
  `op_name`: first from their producers (e.g. the SPMD all-reduce of a
  contract-parallel matmul's partial sums belongs to that matmul), else from
  their consumers (e.g. the `copy-start` / `copy-done` that prefetch a weight
  for a decode-size matmul -- where that matmul's HBM time shows up -- or a
  per-call copy of a parameter), following up to `max_hops` edges. Without a
  scoped neighbor the own `op_name` ('' if none) is kept.

  Args:
    hlo_text: `compiled.as_text()`.
    max_hops: Maximum producer / consumer chain length searched.

  Returns:
    The mapping.
  """
  own: dict[str, str] = {}
  operands: dict[str, list[str]] = {}
  users: dict[str, list[str]] = collections.defaultdict(list)
  for line in hlo_text.splitlines():
    m = _INSTR_RE.match(line)
    if m is None:
      continue
    name, body = m.group(1), m.group(2)
    op = _OPNAME_RE.search(body)
    own[name] = op.group(1) if op else ''
    names = [
        n
        for n in dict.fromkeys(_OPERAND_RE.findall(_METADATA_RE.sub('', body)))
        if n != name
    ]
    operands[name] = names
    for operand in names:
      users[operand].append(name)

  def scoped(n: str) -> bool:
    return scope_of(own.get(n, '')) != OTHER_SCOPE

  def search(start: str, edges: Mapping[str, list[str]]) -> str:
    frontier = list(edges.get(start, []))
    for _ in range(max_hops):
      found = next((own[n] for n in frontier if scoped(n)), '')
      if found or not frontier:
        return found
      nxt: list[str] = []
      for n in frontier:
        nxt.extend(edges.get(n, []))
      frontier = nxt[:64]
    return ''

  out: dict[str, str] = {}
  for name, op_name in own.items():
    if scope_of(op_name) == OTHER_SCOPE:
      op_name = search(name, operands) or search(name, users) or op_name
    out[name] = op_name
  return out


# Instructions whose scope does not make a fusion "span" ops: cheap value
# generators that XLA duplicates into any consumer fusion (and CSEs across
# scopes), and layout `copy`s -- layout assignment inserts those after an
# `opt-barrier` (with the metadata of the value they relayout) and fuses them
# into the consumer, which moves data but fuses no math across the boundary.
_NON_DATA_OPCODES = frozenset({
    'parameter',
    'constant',
    'iota',
    'broadcast',
    'bitcast',
    'get-tuple-element',
    'tuple',
    'copy',
})
_OPCODE_RE = re.compile(r'\s([a-z][a-z0-9\-]*)\(')


def fusion_scope_spans(
    hlo_text: str,
    *,
    aliases: Mapping[str, str] | None = None,
    examples: dict[str, str] | None = None,
) -> tuple[int, collections.Counter[str]]:
  """Counts fusions of the optimized HLO that span several model ops.

  Args:
    hlo_text: `compiled.as_text()`.
    aliases: Op scope -> the op it belongs to at Zero-TIM kernel granularity
      (e.g. `input_norm -> qkv_proj` when Zero-TIM computes the norm inside the
      QKV kernel), so that intended fusions are not counted.
    examples: If given, filled with one example per span key: the fused
      computation's name and its data instructions as `opcode@label`.

  Returns:
    `(num_fusions, counter)`: the number of fusion instructions and, keyed by
    `'+'.join(sorted(labels))`, the number of fused computations whose data
    instructions (not `_NON_DATA_OPCODES`; nested fusions are looked into)
    belong to more than one op. A
    label is the (aliased) `OP_<op>` scope, prefixed `bwd:` for backward
    (`transpose(...)`) instructions; forward and backward instructions of the
    same op do not make a span. Instructions without a scope are ignored.
  """
  aliases = aliases or {}
  comp_labels: dict[str, set[str]] = collections.defaultdict(set)
  comp_ops: dict[str, list[str]] = collections.defaultdict(list)
  nested: dict[str, list[str]] = collections.defaultdict(list)
  fusion_calls: list[str] = []
  current = None
  for line in hlo_text.splitlines():
    instr = _INSTR_RE.match(line)
    if instr is None:
      comp = _COMP_RE.match(line)
      if comp is not None and line.rstrip().endswith('{'):
        current = comp.group(1)
      continue
    body = instr.group(2)
    opcode = _OPCODE_RE.search(' ' + body)
    opcode = opcode.group(1) if opcode else ''
    if opcode == 'fusion':
      call = _CALLS_RE.search(body)
      if call is not None:
        fusion_calls.append(call.group(1))
        if current is not None:
          nested[current].append(call.group(1))
        continue  # A nested fusion contributes its computation's ops.
    op = _OPNAME_RE.search(body)
    if current is None or op is None or opcode in _NON_DATA_OPCODES:
      continue
    scope = scope_of(op.group(1))
    if scope == OTHER_SCOPE:
      continue
    scope = aliases.get(scope, scope)
    label = ('bwd:' + scope) if is_backward(op.group(1)) else scope
    comp_labels[current].add(label)
    comp_ops[current].append(f'{opcode}@{label}')

  def all_labels(comp: str, depth: int = 0) -> set[str]:
    labels = set(comp_labels.get(comp, set()))
    if depth < 8:
      for sub in nested.get(comp, []):
        labels |= all_labels(sub, depth + 1)
    return labels

  spans: collections.Counter[str] = collections.Counter()
  fused = set(fusion_calls)
  inner: set[str] = set()
  for caller, subs in nested.items():
    if caller in fused:
      inner.update(subs)
  top_level = fused - inner
  for comp in fusion_calls:
    if comp not in top_level:
      continue
    labels = all_labels(comp)
    if len({label.removeprefix('bwd:') for label in labels}) > 1:
      key = '+'.join(sorted(labels))
      spans[key] += 1
      if examples is not None and key not in examples:
        examples[key] = f'{comp}: ' + ' '.join(comp_ops[comp][:16])
  return len(fusion_calls), spans


_NUMBERED_ID_RE = re.compile(r'%?[\w\-]+(?:\.\d+)+(?:\.clone)?')


def hlo_signature(hlo_text: str) -> list[str]:
  """Order- and name-insensitive structure of an HLO module.

  The sorted instruction lines with metadata and every numbered identifier
  (`fusion.12`, `fused_computation.3`, ...) replaced; the module's debug
  tables (file names, stack frames) are dropped. Two programs that differ
  only in `jax.named_scope`s (hence in `op_name` metadata, stack frames and
  possibly instruction numbering) have equal signatures.

  Args:
    hlo_text: `compiled.as_text()`.

  Returns:
    The sorted normalized lines.
  """
  lines = []
  for line in hlo_text.splitlines():
    if _INSTR_RE.match(line) is None:
      continue
    line = _METADATA_RE.sub('', line)
    lines.append(_NUMBERED_ID_RE.sub('ID', line).strip())
  return sorted(lines)


# ---------------------------------------------------------------------------
# Profile attribution.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DeviceEvent:
  """One `XLA Ops` event of the device plane."""

  start_ns: float
  duration_ns: float
  name: str
  tf_op: str = ''
  hlo_op: str = ''


def self_times(
    events: Iterable[DeviceEvent],
) -> list[tuple[DeviceEvent, float]]:
  """Pairs every event with its self time (duration minus nested children).

  Control-flow ops (`while`, `conditional`, `call`) can enclose the events of
  their bodies on the same line; their self time excludes the interval union of
  strictly contained children (`event_end <= ancestor_end`). Partially
  overlapping peer ops (e.g. async ops overlapping a sibling or the end of a
  `while`) are not treated as children of each other.

  Args:
    events: Events of one trace line.

  Returns:
    `(event, self_ns)` pairs.
  """
  ordered = sorted(events, key=lambda e: (e.start_ns, -e.duration_ns))
  out: list[tuple[DeviceEvent, float]] = []
  # Active intervals: [event, end_ns, child_union_ns, child_cover_end_ns].
  active: list[list[Any]] = []

  for event in ordered:
    start = event.start_ns
    end = start + event.duration_ns
    still_active: list[list[Any]] = []
    for entry in active:
      if entry[1] <= start:
        out.append((entry[0], max(0.0, entry[0].duration_ns - entry[2])))
      else:
        still_active.append(entry)
    active = still_active
    for entry in reversed(active):
      if entry[1] >= end:
        if end > entry[3]:
          entry[2] += end - max(start, entry[3])
          entry[3] = end
        break
    active.append([event, end, 0.0, start])
  for entry in active:
    out.append((entry[0], max(0.0, entry[0].duration_ns - entry[2])))
  return out


@dataclasses.dataclass
class ScopeProfile:
  """Device time per call, per op scope and direction (microseconds)."""

  calls: int
  module_us: float  # median `XLA Modules` duration of the program per call
  fwd_us: dict[str, float]
  bwd_us: dict[str, float]
  matched_pct: float = 100.0  # % of op self time with a known `op_name`
  debug: str = ''  # the largest `other` ops: instr<op_name tail> us/call

  @property
  def total_us(self) -> float:
    return sum(self.fwd_us.values()) + sum(self.bwd_us.values())


def attribute_events(
    op_events: Iterable[DeviceEvent],
    *,
    op_names: Mapping[str, str],
    calls: int,
    module_us: float,
) -> ScopeProfile:
  """Sums op self times per scope (per call).

  Args:
    op_events: The program's `XLA Ops` events (already restricted to it).
    op_names: HLO instruction name -> `op_name` (`hlo_op_names`); an event's own
      `tf_op` stat is the fallback.
    calls: Number of program executions the events cover.
    module_us: Mean program (`XLA Modules`) duration per call.

  Returns:
    The `ScopeProfile`.
  """
  fwd: dict[str, float] = collections.defaultdict(float)
  bwd: dict[str, float] = collections.defaultdict(float)
  matched_ns = total_ns = 0.0
  unscoped: dict[str, float] = collections.defaultdict(float)
  for event, self_ns in self_times(op_events):
    instr = event.name.lstrip('%').split(' ')[0]
    op_name = (
        op_names.get(event.name)
        or op_names.get(event.hlo_op)
        or op_names.get(instr)
        or event.tf_op
    )
    total_ns += self_ns
    if op_name:
      matched_ns += self_ns
    scope = scope_of(op_name)
    if scope == OTHER_SCOPE:
      unscoped[f'{instr}<{op_name[-80:] or "?"}>'] += self_ns
    target = bwd if is_backward(op_name) else fwd
    target[scope] += self_ns / 1e3 / max(calls, 1)
  top = sorted(unscoped.items(), key=lambda kv: -kv[1])[:5]
  unmatched = [f'{k} {v / 1e3 / max(calls, 1):.1f}us' for k, v in top]
  return ScopeProfile(
      calls=calls,
      module_us=module_us,
      fwd_us=dict(fwd),
      bwd_us=dict(bwd),
      matched_pct=100.0 * matched_ns / total_ns if total_ns else 100.0,
      debug=', '.join(unmatched),
  )


def module_matches(event_name: str, module: str) -> bool:
  """Whether an `XLA Modules` event (`jit_<fn>(<id>)`) is program `module`.

  `module` must end the name (before the `(<id>)` suffix), so that
  `e2e_<p>_xla` does not match `e2e_<p>_xla_barrier`.

  Args:
    event_name: The event name.
    module: The jitted function name.

  Returns:
    Whether the event is an execution of `module`.
  """
  return event_name.split('(')[0].strip().endswith(module)


def traced_module_names(profile_data: Any) -> list[str]:
  """Distinct `XLA Modules` names (without the `(<id>)` suffix) on TPU 0."""
  names = set()
  for plane in profile_data.planes:
    if op_bench_lib.TPU0_PLANE_RE.match(str(plane.name)):
      for line in plane.lines:
        if line.name == 'XLA Modules':
          names.update(str(ev.name).split('(')[0].strip() for ev in line.events)
  return sorted(names)


def profile_scopes(
    profile_data: Any, *, module: str, op_names: Mapping[str, str]
) -> ScopeProfile | None:
  """Per-scope device time of program `module` on TPU 0.

  Args:
    profile_data: A `jax.profiler.ProfileData`.
    module: The program's jitted function name (`module_matches`).
    op_names: `hlo_op_names` of the program.

  Returns:
    The `ScopeProfile` (`module_us` = median execution), or `None` if the
    trace has no execution of `module`.
  """
  for plane in profile_data.planes:
    if not op_bench_lib.TPU0_PLANE_RE.match(str(plane.name)):
      continue
    windows: list[tuple[float, float]] = []
    ops: list[DeviceEvent] = []
    for line in plane.lines:
      if line.name == 'XLA Modules':
        for ev in line.events:
          if module_matches(str(ev.name), module):
            windows.append((float(ev.start_ns), float(ev.end_ns)))
      elif line.name == 'XLA Ops':
        for ev in line.events:
          ops.append(
              DeviceEvent(
                  start_ns=float(ev.start_ns),
                  duration_ns=float(ev.duration_ns),
                  name=str(ev.name),
                  tf_op=op_bench_lib.event_stat(ev, ('tf_op', 'tf_op_name')),
                  hlo_op=op_bench_lib.event_stat(ev, ('hlo_op',)),
              )
          )
    if not windows:
      continue
    windows.sort()
    inside = [
        e for e in ops if any(lo <= e.start_ns < hi for lo, hi in windows)
    ]
    module_us = statistics.median((hi - lo) / 1e3 for lo, hi in windows)
    return attribute_events(
        inside, op_names=op_names, calls=len(windows), module_us=module_us
    )
  return None


# ---------------------------------------------------------------------------
# Running.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class VariantResult:
  """Measurements of one (program, variant)."""

  variant: str
  median_ms: float = float('nan')
  min_ms: float = float('nan')
  samples: int = 0
  inner: int = 1
  compile_s: float = 0.0
  arena_mb: float = 0.0
  temp_mb: float = 0.0
  code_mb: float = 0.0
  max_abs_vs_xla: float = float('nan')
  mean_abs_vs_xla: float = float('nan')
  exact_pct_vs_xla: float = float('nan')
  token_match_pct_vs_xla: float = float('nan')
  grad_norm: float = float('nan')
  num_fusions: int = 0
  spanning_fusions: int = 0  # fusions with ops of > 1 op scope
  spanning_fwd_fusions: int = 0  # ... all of them forward ops
  top_spans: str = ''
  span_example: str = ''  # data ops of one fusion of the top span
  # `optimization_barrier`s in the lowered (pre-XLA) program; XLA's fusion
  # respects them and a late pass then removes them from the final HLO.
  num_barriers: int = 0
  hlo_eq_xla: bool | None = None
  hlo_diff: str = ''  # a few differing signature lines when not equal
  profile: ScopeProfile | None = None
  error: str = ''


@dataclasses.dataclass
class ProgramResult:
  program: Program
  num_layers: int
  device_kind: str
  variants: dict[str, VariantResult]
  dense_flops: float  # model matmul FLOPs per program call (all chips)
  weight_bytes_per_chip: float
  kv_bytes_per_chip: float
  tp_size: int


@dataclasses.dataclass
class Models:
  """The variants of one model (shared parameter arrays)."""

  variants: dict[str, Variant]
  config: qwen3_stock.ModelConfig
  mesh: jax.sharding.Mesh | None
  tp_size: int
  dense_params: int  # parameters touched per token by matmuls
  weight_bytes_per_chip: float  # bytes read per decode step (no embedding)
  # Op scope -> op at Zero-TIM kernel granularity (`fusion_scope_spans`).
  op_aliases: dict[str, str] = dataclasses.field(default_factory=dict)


def build_models(
    config: qwen3_stock.ModelConfig,
    *,
    mesh: jax.sharding.Mesh | None,
    tp_size: int,
    variants: Sequence[str] = VARIANTS,
) -> Models:
  """Stock + Zero-TIM models sharing one parameter set, as `Variant`s.

  Must run inside `mesh` (when given), like `qwen3_canon_benchmark`.

  Args:
    config: Model config (`bench.build_model_config(...)`).
    mesh: The `('fsdp', 'tp')` mesh or `None`.
    tp_size: TP degree.
    variants: Variant names to build.

  Returns:
    The `Models`.
  """
  stock = qwen3_stock.Qwen3(config, rngs=nnx.Rngs(params=0))
  qwen3_canon.init_non_zero_mlp_weights(stock, seed=123)
  canon = nnx.eval_shape(
      lambda: qwen3_canon.Qwen3Canon(
          config,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
  )
  qwen3_canon.copy_weights(stock, canon)
  fuse_attn, fuse_mlp = zero_tim_norm_fusion(canon)
  out: dict[str, Variant] = {}
  for name in variants:
    if name == ZERO_TIM:
      out[name] = make_variant(
          name, canon, config=config, use_canon_logsoftmax=True
      )
    elif name == XLA:
      out[name] = make_variant(
          name, stock, config=config, use_canon_logsoftmax=False
      )
    elif name in (XLA_BARRIER, XLA_SCOPED):
      scoped = ScopedStockQwen3(
          stock,
          barrier=name == XLA_BARRIER,
          fuse_attn_norm=fuse_attn,
          fuse_mlp_norm=fuse_mlp,
      )
      out[name] = make_variant(
          name, scoped, config=config, use_canon_logsoftmax=False
      )
    else:
      raise ValueError(f'unknown variant {name!r}')

  _, params = nnx.split(stock, nnx.Param)
  emb = stock.embedder.input_embedding.value
  total = sum(int(np.prod(p.shape)) for p in jax.tree.leaves(params))
  dense_params = total - int(np.prod(emb.shape))
  itemsize = jnp.dtype(config.param_dtype).itemsize
  return Models(
      variants=out,
      config=config,
      mesh=mesh,
      tp_size=tp_size,
      dense_params=dense_params,
      weight_bytes_per_chip=dense_params * itemsize / tp_size,
      op_aliases={
          **(
              {qwen3_canon.OP_INPUT_NORM: qwen3_canon.OP_QKV_PROJ}
              if fuse_attn
              else {}
          ),
          **(
              {qwen3_canon.OP_POST_NORM: qwen3_canon.OP_GATE_UP_SWIGLU}
              if fuse_mlp
              else {}
          ),
      },
  )


def _program_args(
    program: Program, models: Models, seed: int = 2026
) -> tuple[Any, ...]:
  """Fresh (non-leaf) device args of `program`; identical across calls."""
  key = jax.random.PRNGKey(seed)
  vocab = models.config.vocab_size
  if program.kind == DECODE:
    tokens = jax.random.randint(
        key, (program.batch, 1), 0, vocab, dtype=jnp.int32
    )
    cache = make_decode_cache(
        models.config, program.batch, program.seq, mesh=models.mesh
    )
    return (cache, tokens)
  tokens = jax.random.randint(
      key, (program.batch, program.seq), 0, vocab, dtype=jnp.int32
  )
  return (tokens,)


def _first_output(program: Program, out: Any) -> tuple[np.ndarray, Any]:
  """`(logprobs f32, extra)` of a program output (extra: tokens / grad norm)."""
  if program.kind == DECODE:
    tok, lp, _ = out
    return np.asarray(lp, np.float32), np.asarray(tok)
  if program.kind == FWDBWD:
    lp, gnorm = out
    return np.asarray(lp, np.float32), float(gnorm)
  return np.asarray(out, np.float32), None


class _Runner:
  """A compiled (program, variant) plus its threaded state (decode cache)."""

  def __init__(self, program: Program, variant: Variant, models: Models):
    self.program = program
    self.variant = variant
    args = _program_args(program, models)
    jitted = make_program_fn(program, variant)
    t0 = time.perf_counter()
    lowered = jitted.lower(variant.leaves, *args)
    self.num_barriers = lowered.as_text().count('optimization_barrier')
    self.compiled = lowered.compile()
    self.compile_s = time.perf_counter() - t0
    if program.kind == DECODE:
      self.cache, self.tokens = args
    else:
      (self.tokens,) = args
      self.cache = None

  def __call__(self) -> Any:
    if self.cache is not None:
      out = self.compiled(self.variant.leaves, self.cache, self.tokens)
      self.cache = out[2]
      return out[1]
    return self.compiled(self.variant.leaves, self.tokens)

  def call_full(self) -> Any:
    """One call returning the full output (decode: `(tok, lp, cache)`)."""
    if self.cache is not None:
      out = self.compiled(self.variant.leaves, self.cache, self.tokens)
      self.cache = out[2]
      return out
    return self.compiled(self.variant.leaves, self.tokens)


def _capture_profile(
    runners: Mapping[str, _Runner], *, rounds: int, log_dir: str
) -> Any | None:
  """One trace of `rounds` round-robin executions of all `runners`.

  Every execution is blocked on before the next one is dispatched, so the
  programs never overlap on the device.

  Args:
    runners: The compiled variants of one program.
    rounds: Round-robin rounds.
    log_dir: Where the xplane is written.

  Returns:
    The trace's `ProfileData`.
  """
  os.makedirs(log_dir, exist_ok=True)
  with jax.profiler.trace(
      log_dir, profiler_options=op_bench_lib.tpu_profile_options()
  ) as s:
    for _ in range(rounds):
      for runner in runners.values():
        jax.block_until_ready(runner())
  return op_bench_lib.load_profile(s, log_dir)


def _share_profile(results: Mapping[str, VariantResult]) -> None:
  """Gives `xla` / `xla_scoped` the other's profile if only one was traced.

  Their programs are the same HLO up to metadata (`hlo_eq_xla`); when the TPU
  runtime serves both from one cached executable, the trace names only the
  first one compiled, and both variants' device time is that executable's.

  Args:
    results: Per-variant results of one program (updated in place).
  """
  a, b = results.get(XLA), results.get(XLA_SCOPED)
  if a is None or b is None or not b.hlo_eq_xla:
    return
  if a.profile is None and b.profile is not None:
    a.profile = b.profile
    a.error += ' device time: shared executable with xla_scoped'
  elif b.profile is None and a.profile is not None:
    b.profile = a.profile
    b.error += ' device time: shared executable with xla'


def _diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
  d = np.abs(a.astype(np.float32) - b.astype(np.float32))
  return float(d.max()), float(d.mean()), float(np.mean(a == b) * 100.0)


def run_program(
    program: Program,
    models: Models,
    *,
    warmup: int = 3,
    iters: int = 20,
    target_sample_ms: float = 20.0,
    max_inner: int = 50,
    profile_dir: str | None = None,
    profile_rounds: int = 10,
) -> ProgramResult:
  """Measures one program for every variant of `models` (interleaved).

  Args:
    program: The program.
    models: `build_models(...)`.
    warmup: Warm-up calls per variant (the first one's output is compared).
    iters: Timed samples per variant (round-robin across variants).
    target_sample_ms: A sample batches `inner` back-to-back calls so that it
      lasts about this long (`inner` shared by all variants of the program).
    max_inner: Upper bound of `inner`.
    profile_dir: If set (TPU), one `jax.profiler` trace of the program, all
      variants round-robin for `profile_rounds` rounds, is written under
      `<profile_dir>/<program>`; each variant's median device time per call
      (`XLA Modules`) and its op self time per scope come from it.
    profile_rounds: Executions per variant in the trace.

  Returns:
    The `ProgramResult`.
  """
  results = {name: VariantResult(variant=name) for name in models.variants}
  runners: dict[str, _Runner] = {}
  hlo_texts: dict[str, str] = {}
  for name, variant in models.variants.items():
    res = results[name]
    try:
      runner = _Runner(program, variant, models)
    except Exception as e:  # pylint: disable=broad-exception-caught
      res.error = f'{type(e).__name__}: {str(e)[:300]}'
      if name == ZERO_TIM or name == XLA:
        raise
      continue
    runners[name] = runner
    res.compile_s = runner.compile_s
    mem = bench.memory_profile_from_compiled(runner.compiled)
    res.arena_mb, res.temp_mb, res.code_mb = (
        mem.arena_hbm_mb,
        mem.temp_hbm_mb,
        mem.code_hbm_mb,
    )
    text = runner.compiled.as_text() or ''
    hlo_texts[name] = text
    span_examples: dict[str, str] = {}
    res.num_fusions, spans = fusion_scope_spans(
        text, aliases=models.op_aliases, examples=span_examples
    )
    if spans:
      res.span_example = span_examples[spans.most_common(1)[0][0]][:400]
    res.spanning_fusions = sum(spans.values())
    res.spanning_fwd_fusions = sum(
        n for k, n in spans.items() if 'bwd:' not in k
    )
    res.top_spans = ', '.join(f'{k}:{v}' for k, v in spans.most_common(3))
    res.num_barriers = runner.num_barriers

  if XLA in hlo_texts:
    ref = hlo_signature(hlo_texts[XLA])
    for name, text in hlo_texts.items():
      if name != XLA:
        sig = hlo_signature(text)
        results[name].hlo_eq_xla = sig == ref
        if sig != ref:
          only_here = collections.Counter(sig) - collections.Counter(ref)
          only_ref = collections.Counter(ref) - collections.Counter(sig)
          results[name].hlo_diff = (
              f'+{sum(only_here.values())}/-{sum(only_ref.values())} lines;'
              f' + {list(only_here)[:3]} - {list(only_ref)[:3]}'
          )[:1500]

  # Warm-up; the first call of every variant sees identical inputs.
  first: dict[str, tuple[np.ndarray, Any]] = {}
  warm_ms: dict[str, float] = {}
  for i in range(max(warmup, 1)):
    for name, runner in runners.items():
      t0 = time.perf_counter()
      out = runner.call_full()
      jax.block_until_ready(out)
      warm_ms[name] = (time.perf_counter() - t0) * 1e3
      if i == 0:
        first[name] = _first_output(program, out)
      del out

  if XLA in first:
    ref_lp, ref_extra = first[XLA]
    for name, (lp, extra) in first.items():
      res = results[name]
      res.max_abs_vs_xla, res.mean_abs_vs_xla, res.exact_pct_vs_xla = _diff(
          lp, ref_lp
      )
      if program.kind == DECODE:
        res.token_match_pct_vs_xla = float(np.mean(extra == ref_extra) * 100)
      elif program.kind == FWDBWD:
        res.grad_norm = float(extra)

  fastest = min(warm_ms.values()) if warm_ms else 1.0
  inner = int(min(max_inner, max(1, math.ceil(target_sample_ms / fastest))))
  samples: dict[str, list[float]] = {name: [] for name in runners}
  for _ in range(iters):
    for name, runner in runners.items():
      t0 = time.perf_counter()
      out = None
      for _ in range(inner):
        out = runner()
      jax.block_until_ready(out)
      samples[name].append((time.perf_counter() - t0) * 1e3 / inner)
  for name, ts in samples.items():
    res = results[name]
    res.median_ms = float(np.median(ts))
    res.min_ms = float(np.min(ts))
    res.samples = len(ts)
    res.inner = inner

  if profile_dir is not None and runners:
    try:
      data = _capture_profile(
          runners,
          rounds=profile_rounds,
          log_dir=os.path.join(profile_dir, program.label),
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      data = None
      for name in runners:
        results[name].error += f' profile: {type(e).__name__}: {e}'[:300]
    if data is not None:
      for name in runners:
        results[name].profile = profile_scopes(
            data,
            module=f'e2e_{program.label}_{name}',
            op_names=hlo_op_names(hlo_texts[name]),
        )
      _share_profile(results)
      for name in runners:
        if results[name].profile is None:
          results[name].error += (
              f' not in trace (modules: {traced_module_names(data)})'
          )[:400]

  config = models.config
  flops = 2.0 * models.dense_params * program.rows
  if program.kind == FWDBWD:
    flops *= 3.0
  kv_bytes = 0.0
  if program.kind == DECODE:
    kv_bytes = (
        2.0
        * config.num_layers
        * program.batch
        * program.seq
        * config.num_kv_heads
        * config.head_dim
        * jnp.dtype(config.dtype).itemsize
        / models.tp_size
    )
  del runners
  return ProgramResult(
      program=program,
      num_layers=config.num_layers,
      device_kind=str(jax.devices()[0].device_kind),
      variants=results,
      dense_flops=flops,
      weight_bytes_per_chip=models.weight_bytes_per_chip,
      kv_bytes_per_chip=kv_bytes,
      tp_size=models.tp_size,
  )


def run_programs(
    programs: Sequence[Program],
    *,
    config: qwen3_stock.ModelConfig,
    tp_size: int,
    variants: Sequence[str] = VARIANTS,
    **kwargs,
) -> list[ProgramResult]:
  """`run_program` for every program, models built once inside the mesh."""
  mesh = None
  if tp_size > 1:
    devices = np.asarray(jax.devices()[:tp_size]).reshape(1, tp_size)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  ctx = mesh if mesh is not None else contextlib.nullcontext()
  with ctx:
    models = build_models(config, mesh=mesh, tp_size=tp_size, variants=variants)
    return [run_program(p, models, **kwargs) for p in programs]


# ---------------------------------------------------------------------------
# Reports.
# ---------------------------------------------------------------------------


def _fmt(x: float, spec: str = '.3f') -> str:
  return (
      '-'
      if x is None or (isinstance(x, float) and math.isnan(x))
      else (format(x, spec))
  )


def _ratio(num: float, den: float) -> str:
  if not (num > 0 and den > 0):
    return '-'
  return f'{num / den:.2f}x'


def format_e2e_table(results: Sequence[ProgramResult]) -> str:
  """Latency table: one row per program, variants side by side."""
  if not results:
    return ''
  r0 = results[0]
  kind, peak_flops, peak_bw = chip_peaks(r0.device_kind or None)
  lines = [
      (
          f'Device: {kind} x{r0.tp_size} (TP={r0.tp_size}), Qwen3-8B dims,'
          f' L={r0.num_layers}. `ms` = median device time per call (XLA Modules'
          ' on TPU 0, one trace per program, variants round-robin); `wall` ='
          ' median host time per call (`inner` back-to-back calls per sample,'
          ' variants round-robin; includes dispatch where it is not hidden).'
          ' Ratios use `ms` (wall on CPU): fusion gain = xla_barrier / xla;'
          ' Pallas vs XLA = zero_tim / xla_barrier; Zero-TIM cost = zero_tim /'
          ' xla. Roofline: dense TF/s per chip = 2*M*P_dense (x3 fwd+bwd) / ms'
          ' / TP; decode GB/s per chip = (dense weights + KV cache per chip)'
          ' / ms.'
      ),
      '',
      (
          '| program | M | zero_tim ms | xla ms | xla_barrier ms | xla_scoped'
          ' ms | fusion gain | Pallas vs XLA | Zero-TIM cost | zero_tim'
          ' roofline | xla roofline | wall zero_tim / xla / xla_barrier /'
          ' xla_scoped | inner x samples |'
      ),
      (
          '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
          ' ---: | ---: | ---: | ---: |'
      ),
  ]
  for r in results:
    v = r.variants
    has_profile = any(x.profile is not None for x in v.values())

    def ms(name, v=v, has_profile=has_profile):
      x = v.get(name)
      if x is None:
        return float('nan')
      if has_profile:
        return (
            x.profile.module_us / 1e3 if x.profile is not None else float('nan')
        )
      return x.median_ms

    def wall(name, v=v):
      return _fmt(v[name].median_ms) if name in v else '-'

    def roof(t_ms, r=r):
      if not t_ms > 0:
        return '-'
      if r.program.kind == DECODE:
        gbs = (r.weight_bytes_per_chip + r.kv_bytes_per_chip) / (t_ms * 1e-3)
        pct = f' ({gbs / peak_bw * 100:.0f}%)' if peak_bw else ''
        return f'{gbs / 1e9:.0f} GB/s{pct}'
      tfs = r.dense_flops / r.tp_size / (t_ms * 1e-3)
      pct = f' ({tfs / peak_flops * 100:.0f}%)' if peak_flops else ''
      return f'{tfs / 1e12:.0f} TF/s{pct}'

    any_v = next(iter(v.values()))
    lines.append(
        f'| `{r.program.label}` | {r.program.rows} | {_fmt(ms(ZERO_TIM))} |'
        f' {_fmt(ms(XLA))} | {_fmt(ms(XLA_BARRIER))} |'
        f' {_fmt(ms(XLA_SCOPED))} | {_ratio(ms(XLA_BARRIER), ms(XLA))} |'
        f' {_ratio(ms(ZERO_TIM), ms(XLA_BARRIER))} |'
        f' {_ratio(ms(ZERO_TIM), ms(XLA))} | {roof(ms(ZERO_TIM))} |'
        f' {roof(ms(XLA))} | {wall(ZERO_TIM)} / {wall(XLA)} /'
        f' {wall(XLA_BARRIER)} / {wall(XLA_SCOPED)} |'
        f' {any_v.inner} x {any_v.samples} |'
    )
  return '\n'.join(lines)


def format_check_table(results: Sequence[ProgramResult]) -> str:
  """Per-variant numerics / HBM / HLO checks."""
  lines = [
      (
          '| program | variant | max abs vs xla | mean abs vs xla | exact % |'
          ' token match % | grad norm | arena MB | code MB | fusions (cross-op,'
          ' of them fwd-only) | top cross-op spans | opt-barriers | HLO == xla'
          ' | compile s | error |'
      ),
      (
          '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
          ' ---: | :--- | ---: | :---: | ---: | :--- |'
      ),
  ]
  for r in results:
    for name in VARIANTS:
      if name not in r.variants:
        continue
      x = r.variants[name]
      lines.append(
          f'| `{r.program.label}` | {name} | {_fmt(x.max_abs_vs_xla, ".3e")} |'
          f' {_fmt(x.mean_abs_vs_xla, ".3e")} |'
          f' {_fmt(x.exact_pct_vs_xla, ".1f")} |'
          f' {_fmt(x.token_match_pct_vs_xla, ".1f")} |'
          f' {_fmt(x.grad_norm, ".4e")} | {x.arena_mb:.1f} |'
          f' {x.code_mb:.1f} | {x.num_fusions} ({x.spanning_fusions},'
          f' {x.spanning_fwd_fusions}) |'
          f' {x.top_spans or "-"} | {x.num_barriers} |'
          f' {"-" if x.hlo_eq_xla is None else x.hlo_eq_xla} |'
          f' {x.compile_s:.0f} | {x.error or "-"} |'
      )
  examples = []
  for r in results:
    for name in (XLA_BARRIER, ZERO_TIM):
      if name in r.variants and r.variants[name].span_example:
        examples.append(
            f'- `{r.program.label}` {name}: {r.variants[name].span_example}'
        )
  if examples:
    lines += ['', 'Example cross-op fusion (data ops as opcode@op):'] + examples
  return '\n'.join(lines)


def format_scope_table(result: ProgramResult) -> str:
  """In-program device time per op scope (TPU 0, microseconds per call)."""
  profiled = [
      n
      for n in PROFILED_VARIANTS
      if n in result.variants and result.variants[n].profile is not None
  ]
  if not profiled:
    return f'`{result.program.label}`: no profile'
  has_bwd = result.program.kind == FWDBWD
  header = ['op']
  for n in profiled:
    header += [f'{n} fwd', f'{n} bwd'] if has_bwd else [n]
  lines = [
      (
          f'`{result.program.label}` (M={result.program.rows}): device self'
          " time per op scope, us per call, TPU 0 (`xla_scoped` = `xla`'s"
          ' HLO).'
      ),
      '',
      '| ' + ' | '.join(header) + ' |',
      '| :--- |' + ' ---: |' * (len(header) - 1),
  ]
  ops = list(qwen3_canon.OP_NAMES) + [OTHER_SCOPE]
  for op in ops:
    cells = [op]
    for n in profiled:
      prof = result.variants[n].profile
      assert prof is not None
      cells.append(f'{prof.fwd_us.get(op, 0.0):.1f}')
      if has_bwd:
        cells.append(f'{prof.bwd_us.get(op, 0.0):.1f}')
    lines.append('| ' + ' | '.join(cells) + ' |')
  for label, getter in (
      (
          '**sum of ops**',
          lambda p: (sum(p.fwd_us.values()), sum(p.bwd_us.values())),
      ),
      ('**program (XLA Modules)**', lambda p: (p.module_us, float('nan'))),
  ):
    cells = [label]
    for n in profiled:
      prof = result.variants[n].profile
      assert prof is not None
      f, b = getter(prof)
      if has_bwd:
        cells += [_fmt(f, '.1f'), _fmt(b, '.1f')]
      else:
        cells.append(_fmt(f, '.1f'))
    lines.append('| ' + ' | '.join(cells) + ' |')
  cells = ['op time with known op_name %']
  debug = []
  for n in profiled:
    prof = result.variants[n].profile
    assert prof is not None
    cells += [f'{prof.matched_pct:.1f}'] + ([''] if has_bwd else [])
    if prof.debug:
      debug.append(f'{n} top `other`: {prof.debug}')
  lines.append('| ' + ' | '.join(cells) + ' |')
  lines += [''] + debug if debug else []
  return '\n'.join(lines)


# Op groups at Zero-TIM kernel granularity (`all_enabled` at Qwen3-8B fuses
# each norm into the projection that follows it, and the final norm sits
# right before the head) for `format_group_table`.
OP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('embed', (qwen3_canon.OP_EMBED,)),
    ('norm+qkv', (qwen3_canon.OP_INPUT_NORM, qwen3_canon.OP_QKV_PROJ)),
    ('qk_norm_rope', (qwen3_canon.OP_QK_NORM_ROPE,)),
    ('attention', (qwen3_canon.OP_ATTENTION,)),
    ('o_proj+TP sum', (qwen3_canon.OP_O_PROJ,)),
    ('residual x2 (*)', (qwen3_canon.OP_RESIDUAL,)),
    (
        'post_norm+gate_up+swiglu',
        (qwen3_canon.OP_POST_NORM, qwen3_canon.OP_GATE_UP_SWIGLU),
    ),
    ('down_proj+TP sum', (qwen3_canon.OP_DOWN_PROJ,)),
    ('final_norm+lm_head', (qwen3_canon.OP_FINAL_NORM, qwen3_canon.OP_LM_HEAD)),
    ('logprob', (qwen3_canon.OP_LOGPROB,)),
    ('other', (OTHER_SCOPE,)),
)
# Overlapping summary rows of `format_group_table`: Zero-TIM's fixed-order TP
# sum combine is XLA glue that fuses into the residual add (its time is booked
# on `residual`), so the two contract-parallel projections are compared
# together with their sums and the residual adds.
OP_SUMMARY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        'o_proj+down_proj+TP sums+residual x2',
        (
            qwen3_canon.OP_O_PROJ,
            qwen3_canon.OP_DOWN_PROJ,
            qwen3_canon.OP_RESIDUAL,
        ),
    ),
)


def format_group_table(result: ProgramResult) -> str:
  """`OP_GROUPS` device time (fwd + bwd, ms per call) with ratios."""
  v = result.variants
  names = (ZERO_TIM, XLA_BARRIER, XLA_SCOPED)
  if any(n not in v or v[n].profile is None for n in names):
    return f'`{result.program.label}`: no grouped profile'

  def total(name: str, ops: Sequence[str]) -> float:
    prof = v[name].profile
    assert prof is not None
    return sum(prof.fwd_us.get(o, 0.0) + prof.bwd_us.get(o, 0.0) for o in ops)

  def ratio(num: float, den: float) -> str:
    return f'{num / den:.2f}x' if den > 5.0 else '-'  # den > 5 us

  lines = [
      (
          f'`{result.program.label}` (M={result.program.rows}): device time per'
          ' op group, ms per call (fwd + bwd), TPU 0. Barriers block fusion,'
          " not XLA's async weight prefetch (memory-space assignment) across"
          " ops: at decode xla / xla_barrier book a matmul's weight DMA on the"
          ' preceding op (e.g. qkv_proj on input_norm), so compare decode per'
          ' group / program, and zero_tim / xla_barrier there also includes'
          ' that XLA prefetch advantage. (*) zero_tim: includes the'
          ' fixed-order TP-sum combine of o_proj / down_proj, fused into the'
          ' add; see the summary row.'
      ),
      '',
      (
          '| op group | zero_tim | xla_barrier | xla (scoped) | zero_tim /'
          ' xla_barrier | xla_barrier / xla |'
      ),
      '| :--- | ---: | ---: | ---: | ---: | ---: |',
  ]
  for label, ops in OP_GROUPS + OP_SUMMARY_GROUPS:
    zt, bar, x = (total(n, ops) for n in names)
    if (label, ops) in OP_SUMMARY_GROUPS:
      label = f'_{label}_'
    lines.append(
        f'| {label} | {zt / 1e3:.2f} | {bar / 1e3:.2f} | {x / 1e3:.2f} |'
        f' {ratio(zt, bar)} | {ratio(bar, x)} |'
    )
  profiles = [v[n].profile for n in names]
  zt, bar, x = (p.module_us if p is not None else 0.0 for p in profiles)
  lines.append(
      f'| **program** | {zt / 1e3:.2f} | {bar / 1e3:.2f} | {x / 1e3:.2f} |'
      f' {ratio(zt, bar)} | {ratio(bar, x)} |'
  )
  return '\n'.join(lines)


def results_to_json(results: Sequence[ProgramResult]) -> list[dict[str, Any]]:
  """JSON-serializable form of `results`."""
  out = []
  for r in results:
    out.append({
        'program': r.program.label,
        'rows': r.program.rows,
        'num_layers': r.num_layers,
        'device_kind': r.device_kind,
        'tp_size': r.tp_size,
        'dense_flops': r.dense_flops,
        'variants': {
            name: dataclasses.asdict(v) for name, v in r.variants.items()
        },
    })
  return out
