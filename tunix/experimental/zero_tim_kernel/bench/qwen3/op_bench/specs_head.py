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
"""Vocab head op cases: final hidden `x[M, D]` -> per-token target log-probs.

`logprob[m] = log_softmax(x @ W)[m, labels[m]]` (temperature 1.0) with
`W[D, V]` (Qwen3-8B: `D = 4096`, `V = 151936`), forward and forward+backward
w.r.t. `(x, W)`.

Ops:

* `lm_head_logprob` -- TP=4 mesh, `W` vocab-sharded `P(None, 'tp')`
  (`V / 4 = 37984` columns per rank), `x` / `labels` replicated, exactly as in
  the model.
  - `zero_tim`: the canonical model's path (`Qwen3Canon.compute_final_logits`
    with `use_fixed_lm_head` + `compute_token_logprobs` with
    `use_canon_logsoftmax`, `exact_residual_dtype=bf16` as in
    `next_token_logprobs`): per-rank `fixed_lm_head.fixed_m_lm_head_local`
    (`FIXED_M = 256` chunked Pallas head, bf16 logits) in a `shard_map`,
    then `canonical_logsoftmax.vocab_parallel_token_logprobs` (Pallas Stages
    1+2 normalizer, 1024-column halo `ppermute`, summary `all_gather`).
  - `xla`: stock math under GSPMD: bf16 `jnp.dot` -> f32
    `jax.nn.log_softmax` -> `take_along_axis` (`tunix.models.qwen3` +
    `compute_token_logprobs(use_canon_logsoftmax=False)`).
  - `zt_head+xla_logprob` / `xla_head+zt_logprob`: the two halves swapped
    (same bf16 logits contract), splitting the `zero_tim` vs `xla` gap into
    LM-head projection and log-softmax/gather parts.
  - (op `lm_head_logprob_prepadded_w`) `zero_tim` with every rank's `W`
    shard stored pre-padded to the `padded_matmul` tile (`37984 -> 38144`):
    the model keeps `W` unpadded and `padded_matmul.matmul` `jnp.pad`s the
    shard on every call; this row prices that copy.
  - `tokamax_mosaic_tpu_vp` (TPU only): tokamax's fused Mosaic linear+CE
    kernel run per rank on its `[D, V/4]` shard. The public
    `linear_softmax_cross_entropy_loss` API has no vocab-parallel mode (it
    returns only the loss, not the log-sum-exp, so shards cannot be combined;
    under GSPMD the Pallas call would replicate `W`). This bench-only wrapper
    uses the public `tokamax.ops.tpu.LinearSoftmaxCrossEntropyLoss` Op with
    `return_residuals=True` to get the per-rank `lse`, combines
    `lse_global = logsumexp_r(lse_r)` and the target logit over TP, and runs
    the Op's own VJP kernel per rank with `lse_global` (which yields the global
    softmax restricted to the shard), then `psum`s `dx`.
* `lm_head_logprob_1dev_v{V/4}` / `lm_head_logprob_1dev_v{V}` -- single
  device, unsharded `W` of `V/4` (= one rank's work, without TP collectives)
  or the full `V`; the public tokamax API as-is:
  - `zero_tim`: the model's TP=1 path (`fixed_m_lm_head_local` +
    `canonical_logsoftmax.token_logprobs`).
  - `xla`: as above, one device.
  - `tokamax_mosaic_tpu` (TPU only) / `tokamax_chunked_xla`:
    `-linear_softmax_cross_entropy_loss(x, labels, W, reduction='none',
    implementation=...)`.

Numerics: `zero_tim` and `xla` round the logits to bf16 (the model's LM head
output dtype) before the f32 log-softmax; tokamax keeps the f32 MXU
accumulator, so `tokamax_*` vs `zero_tim` differ by bf16 logit rounding
(`~|logit| * 2^-9`), not by a semantic difference. Errors vs f64 are computed
from the bf16 inputs without logit rounding (decode sizes only).

The tokamax Mosaic kernel does not compile for `M % 8 != 0` (M=1), so both
tokamax impls zero-pad the rows to a multiple of 8 (like Zero-TIM's own
row buckets) and slice the result.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
from typing import Any, Callable, Literal

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import tokamax
from tokamax.ops import tpu as tokamax_tpu
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import fixed_lm_head
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib

P = jax.sharding.PartitionSpec
TP_AXIS = 'tp'
# f64 reference only where the host `[M, V]` f64 matmul stays cheap.
REFERENCE_MAX_M = 128
_REFERENCE_CHUNK = 8192
# The tokamax Mosaic kernel needs M % 8 == 0 (its row-slice DMA must be
# sublane aligned; M=1 fails to compile); its rows are zero-padded to this.
_TOKAMAX_ROW_ALIGN = 8
# Optional cap on the single-device full-V sweep (`[M, V]` f32 logits are
# 10 GB at M=16384: fits the 95 GB v5p pool, would not fit a 16 GB v5e).
FULL_V_1DEV_MAX_M = None


@dataclasses.dataclass(frozen=True)
class HeadDims:
  hidden: int
  vocab: int  # Full vocabulary (sharded over TP for the mesh case).
  tp: int


QWEN3_8B_TP4 = HeadDims(
    hidden=op_bench_lib.HIDDEN, vocab=op_bench_lib.VOCAB, tp=op_bench_lib.TP
)
# CPU interpret-mode smoke: `V / TP = 1100` is >= the 1024-column tile (the
# vocab-parallel admission rule) and not tile-aligned, so the halo exchange
# runs as for Qwen3's 37984.
TINY = HeadDims(hidden=256, vocab=4 * 1100, tp=4)


def _interpret() -> bool:
  return jax.default_backend() != 'tpu'


def _on_tpu() -> bool:
  return jax.default_backend() == 'tpu'


def _label(m: int) -> str:
  return f'decode_m{m}' if m < 1024 else f'train_m{m}'


# ------------------------------------------------------------------ zero_tim


def _zero_tim_head_local(x: jax.Array, w: jax.Array) -> jax.Array:
  """`qwen3_model_canon._fixed_m_lm_head_2d_local`: bf16 `[M, V_local]`."""
  contract = op_bench_lib.CONTRACT
  hidden, vocab = int(w.shape[0]), int(w.shape[1])
  return fixed_lm_head.fixed_m_lm_head_local(
      x.astype(jnp.bfloat16),
      w.astype(jnp.bfloat16),
      local_matmul=fixed_lm_head.canonical_local_matmul(
          contract, interpret=_interpret()
      ),
      fixed_m=fixed_lm_head.FIXED_M,
      block_m=fixed_lm_head.BM,
      block_n=fixed_lm_head.BN
      if vocab >= fixed_lm_head.BN
      else contract.block_n,
      block_k=fixed_lm_head.BK if hidden >= 1024 else contract.block_k,
      use_fast_plain_vjp=True,
  )


def zero_tim_head(
    x: jax.Array, w: jax.Array, *, mesh: jax.sharding.Mesh | None
) -> jax.Array:
  """`_fixed_m_lm_head_2d`: bf16 logits `[M, V]` (`P(None, 'tp')` on a mesh)."""
  if mesh is None:
    return _zero_tim_head_local(x, w)
  # Vocab-parallel head: `x` replicated, `W` column-sharded; `dx` is the
  # transpose `psum` of the `check_vma=False` map.
  return jax.shard_map(
      _zero_tim_head_local,
      mesh=mesh,
      in_specs=(P(None, None), P(None, TP_AXIS)),
      out_specs=P(None, TP_AXIS),
      check_vma=False,
  )(x, w)


def zero_tim_token_logprobs(
    logits: jax.Array, labels: jax.Array, *, mesh: jax.sharding.Mesh | None
) -> jax.Array:
  """`compute_token_logprobs(use_canon_logsoftmax=True)` on bf16 logits."""
  labels = labels.astype(jnp.int32)
  if mesh is None:
    # TP=1 with `exact_residual_dtype == logits.dtype`: the bare kernel.
    return canonical_logsoftmax.token_logprobs(
        logits, labels, interpret=_interpret()
    )
  # Under the ('fsdp'=1, 'tp') mesh: no data axes.
  return canonical_logsoftmax.vocab_parallel_token_logprobs(
      logits,
      labels,
      mesh=mesh,
      tp_axis=TP_AXIS,
      tp_size=int(mesh.shape[TP_AXIS]),
      data_axes=(),
      num_shards=1,
      interpret=_interpret(),
      exact_residual_dtype=jnp.bfloat16,
  )


def zero_tim_padded_vocab_local(v_local: int, hidden: int) -> int:
  """Columns `padded_matmul` pads a `[hidden, v_local]` head shard to."""
  contract = op_bench_lib.CONTRACT
  _, n_pad = padded_matmul.padded_matmul_extents(
      hidden,
      v_local,
      contract=contract,
      block_k=fixed_lm_head.BK if hidden >= 1024 else contract.block_k,
      block_n=fixed_lm_head.BN
      if v_local >= fixed_lm_head.BN
      else (contract.block_n),
  )
  return n_pad


def zero_tim_prepadded_logprobs(
    x: jax.Array,
    w_padded: jax.Array,
    labels: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    v_local: int,
) -> jax.Array:
  """`zero_tim` with each rank's `W` shard stored pre-padded (no per-call pad).

  `w_padded` is `[D, TP * n_pad]` sharded `P(None, 'tp')`; rank `r` holds its
  `v_local` real columns followed by `n_pad - v_local` zero columns, so
  `padded_matmul` runs the identical tiles without `jnp.pad`-copying the
  shard; the logits are sliced back to `v_local` (as `padded_matmul` already
  does after its own pad).

  Args:
    x: `[M, D]` replicated.
    w_padded: Pre-padded head weight (see above).
    labels: `[M]` replicated.
    mesh: TP mesh.
    v_local: Real columns per rank (`V / TP`).

  Returns:
    `[M]` f32 log-probs, bitwise equal to `zero_tim_logprobs` on the
    unpadded weight.
  """

  def local(x_r, w_r):
    return _zero_tim_head_local(x_r, w_r)[:, :v_local]

  logits = jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(P(None, None), P(None, TP_AXIS)),
      out_specs=P(None, TP_AXIS),
      check_vma=False,
  )(x, w_padded)
  return zero_tim_token_logprobs(logits, labels, mesh=mesh)


# ----------------------------------------------------------------------- xla


def xla_head(
    x: jax.Array, w: jax.Array, *, mesh: jax.sharding.Mesh | None
) -> jax.Array:
  """Stock LM head: bf16 `jnp.dot` (GSPMD keeps the logits vocab-sharded)."""
  logits = jnp.dot(x, w)  # bf16, like the stock Qwen3 LM head einsum.
  if mesh is not None:
    logits = jax.lax.with_sharding_constraint(
        logits, jax.sharding.NamedSharding(mesh, P(None, TP_AXIS))
    )
  return logits


def xla_token_logprobs(
    logits: jax.Array, labels: jax.Array, *, mesh: jax.sharding.Mesh | None
) -> jax.Array:
  """`compute_token_logprobs(use_canon_logsoftmax=False)`: f32 log_softmax."""
  del mesh  # GSPMD.
  logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  return jnp.take_along_axis(logp, labels.astype(jnp.int32)[:, None], axis=-1)[
      :, 0
  ]


def head_logprobs(
    x: jax.Array,
    w: jax.Array,
    labels: jax.Array,
    *,
    head: Callable[..., jax.Array],
    logprobs: Callable[..., jax.Array],
    mesh: jax.sharding.Mesh | None,
) -> jax.Array:
  """`logprobs(head(x, W), labels)`: any head with any normalizer."""
  return logprobs(head(x, w, mesh=mesh), labels, mesh=mesh)


zero_tim_logprobs = functools.partial(
    head_logprobs, head=zero_tim_head, logprobs=zero_tim_token_logprobs
)
xla_logprobs = functools.partial(
    head_logprobs, head=xla_head, logprobs=xla_token_logprobs
)
# Decomposition of the zero_tim vs xla gap (same output as both).
zero_tim_head_xla_logprobs = functools.partial(
    head_logprobs, head=zero_tim_head, logprobs=xla_token_logprobs
)
xla_head_zero_tim_logprobs = functools.partial(
    head_logprobs, head=xla_head, logprobs=zero_tim_token_logprobs
)


# ------------------------------------------------------------------- tokamax


def tokamax_logprobs(
    x: jax.Array,
    w: jax.Array,
    labels: jax.Array,
    *,
    implementation: Literal['mosaic_tpu', 'chunked_xla'],
) -> jax.Array:
  """Public tokamax API, single device: `-CE(reduction='none')`."""
  m = int(x.shape[0])
  x_p, labels_p = _pad_rows(x, labels)
  loss = tokamax.linear_softmax_cross_entropy_loss(
      x_p, labels_p, w, reduction='none', implementation=implementation
  )
  return -loss[:m].astype(jnp.float32)


def _pad_rows(x: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Zero-pads rows to `_TOKAMAX_ROW_ALIGN` (label 0, sliced off after)."""
  m = int(x.shape[0])
  mp = model_contracts.round_up(m, _TOKAMAX_ROW_ALIGN)
  if mp == m:
    return x, labels
  return (
      jnp.pad(x, ((0, mp - m), (0, 0))),
      jnp.pad(labels, ((0, mp - m),)),
  )


def _local_labels(
    labels: jax.Array, v_local: int
) -> tuple[jax.Array, jax.Array]:
  """This rank's label column (`-1` = not in this vocab shard) and mask."""
  v_start = lax.axis_index(TP_AXIS) * v_local
  local = labels.astype(jnp.int32) - v_start
  in_shard = (local >= 0) & (local < v_local)
  return jnp.where(in_shard, local, -1), in_shard


def tokamax_vocab_parallel_logprobs(
    x: jax.Array,
    w: jax.Array,
    labels: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    op: Any = None,
) -> jax.Array:
  """Per-rank tokamax linear+CE on `W[:, V/TP]`, combined over TP.

  Forward per rank: `(loss_r, lse_r) = op(x, local_labels, W_r)`; an
  out-of-shard label (`-1`) matches no one-hot column, so `loss_r = lse_r`
  there and `lse_r - loss_r` is the target logit on the owning rank. Then
  `logprob = psum(target) - logsumexp_r(lse_r)`.

  Backward per rank: `op.vjp` with `lse_global` instead of `lse_r` computes
  `(exp(x W_r - lse_global) - onehot_r) * dloss`, i.e. the exact global
  softmax gradient restricted to the shard (`dloss = -dlogprob`): `dW_r` is
  local and `dx = psum_r(dx_r)`.

  Args:
    x: `[M, D]` replicated.
    w: `[D, V]` sharded `P(None, 'tp')`.
    labels: `[M]` replicated.
    mesh: Mesh with a `'tp'` axis.
    op: A tokamax `LinearSoftmaxCrossEntropyLoss` Op instance (default: the
      Mosaic TPU kernel).

  Returns:
    `[M]` f32 target log-probs, replicated.
  """
  # `Any`: the Op's `vjp` field is typed optional; this Op always sets it.
  ce_op: Any = tokamax_tpu.LinearSoftmaxCrossEntropyLoss() if op is None else op
  tp = int(mesh.shape[TP_AXIS])
  v_local = int(w.shape[1]) // tp

  def fwd_local(x_r, w_r, labels_r):
    local, in_shard = _local_labels(labels_r, v_local)
    loss_r, (lse_r,) = ce_op(
        x_r, local, w_r, reduction='none', return_residuals=True
    )
    loss_r = loss_r.astype(jnp.float32)
    lse_r = lse_r.astype(jnp.float32)
    lse_all = lax.all_gather(lse_r, TP_AXIS)  # [TP, M]
    lse_max = jnp.max(lse_all, axis=0)
    lse_g = lse_max + jnp.log(jnp.sum(jnp.exp(lse_all - lse_max), axis=0))
    target = lax.psum(jnp.where(in_shard, lse_r - loss_r, 0.0), TP_AXIS)
    return target - lse_g, lse_g

  def bwd_local(x_r, w_r, labels_r, lse_g, cot):
    local, _ = _local_labels(labels_r, v_local)
    dloss = -cot.astype(jnp.float32)
    dx_r, _, dw_r = ce_op.vjp(
        (lse_g,), dloss, dloss, x_r, local, w_r, reduction='none'
    )
    dx = lax.psum(dx_r.astype(jnp.float32), TP_AXIS)
    return dx.astype(x_r.dtype), dw_r.astype(w_r.dtype)

  rep, col = P(), P(None, TP_AXIS)
  fwd_map = jax.shard_map(
      fwd_local,
      mesh=mesh,
      in_specs=(P(None, None), col, rep),
      out_specs=(rep, rep),
      check_vma=False,
  )
  bwd_map = jax.shard_map(
      bwd_local,
      mesh=mesh,
      in_specs=(P(None, None), col, rep, rep, rep),
      out_specs=(P(None, None), col),
      check_vma=False,
  )

  @jax.custom_vjp
  def f(x_in, w_in, labels_in):
    return fwd_map(x_in, w_in, labels_in)[0]

  def f_fwd(x_in, w_in, labels_in):
    out, lse_g = fwd_map(x_in, w_in, labels_in)
    return out, (x_in, w_in, labels_in, lse_g)

  def f_bwd(res, cot):
    x_in, w_in, labels_in, lse_g = res
    dx, dw = bwd_map(x_in, w_in, labels_in, lse_g, cot)
    return dx, dw, None

  f.defvjp(f_fwd, f_bwd)
  m = int(x.shape[0])
  x_p, labels_p = _pad_rows(x, labels)
  return f(x_p, w, labels_p)[:m]


# --------------------------------------------------------------------- cases


def _reference(x: np.ndarray, w: np.ndarray, labels: np.ndarray) -> np.ndarray:
  """f64 log-softmax of the bf16-valued inputs (no logit rounding).

  Streams `W` in vocab chunks (online log-sum-exp) so host memory stays at
  `O(D * chunk)` f64 instead of a full f64 copy of `W` (5 GB for Qwen3-8B).

  Args:
    x: `[M, D]` host array.
    w: `[D, V]` host array.
    labels: `[M]` host int array.

  Returns:
    `[M]` f64 target log-probs.
  """
  x64 = np.asarray(x, np.float64)
  labels = np.asarray(labels, np.int64)
  m, vocab = x64.shape[0], w.shape[1]
  run_max = np.full((m,), -np.inf)
  run_sum = np.zeros((m,))
  target = np.zeros((m,))
  for start in range(0, vocab, _REFERENCE_CHUNK):
    stop = min(vocab, start + _REFERENCE_CHUNK)
    logits = x64 @ np.asarray(w[:, start:stop], np.float64)
    new_max = np.maximum(run_max, logits.max(axis=-1))
    run_sum = run_sum * np.exp(run_max - new_max) + np.exp(
        logits - new_max[:, None]
    ).sum(axis=-1)
    run_max = new_max
    hit = (labels >= start) & (labels < stop)
    rows = np.nonzero(hit)[0]
    target[rows] = logits[rows, labels[rows] - start]
  return target - (run_max + np.log(run_sum))


def make_args(key, *, m, hidden, vocab, mesh):
  kx, kw, kl = jax.random.split(key, 3)
  # Final-norm output ~ unit RMS; W scaled so logits have O(1-10) spread.
  x = op_bench_lib.random_bf16(kx, (m, hidden))
  w = op_bench_lib.random_bf16(kw, (hidden, vocab), scale=2.0 * hidden**-0.5)
  labels = jax.random.randint(kl, (m,), 0, vocab, jnp.int32)
  return (
      op_bench_lib.put(x, mesh, None, None),
      op_bench_lib.put(w, mesh, None, TP_AXIS),
      op_bench_lib.put(labels, mesh, None),
  )


def _batch_invariance(fn, key, *, m, hidden, vocab, mesh):
  """Rows `[:1]` and `[:m // 2]` of the M-row run == the 1 / M/2-row runs."""
  args = make_args(key, m=m, hidden=hidden, vocab=vocab, mesh=mesh)
  sizes = tuple(sorted({1, max(1, m // 2)} - {m}))
  if not sizes:
    return {}
  return {
      'rows_1_and_half_vs_M': op_bench_lib.rows_invariant(
          fn, args, row_argnums=(0, 2), sizes=sizes
      )
  }


def make_args_prepadded(key, *, m, hidden, vocab, mesh):
  """`make_args` with each rank's `W` shard zero-padded to `padded_matmul`'s N."""
  x, w, labels = make_args(key, m=m, hidden=hidden, vocab=vocab, mesh=None)
  tp = int(mesh.shape[TP_AXIS])
  v_local = vocab // tp
  n_pad = zero_tim_padded_vocab_local(v_local, hidden)
  w_padded = jnp.pad(
      w.reshape(hidden, tp, v_local), ((0, 0), (0, 0), (0, n_pad - v_local))
  ).reshape(hidden, tp * n_pad)
  return (
      op_bench_lib.put(x, mesh, None, None),
      op_bench_lib.put(w_padded, mesh, None, TP_AXIS),
      op_bench_lib.put(labels, mesh, None),
  )


def _matches_unpadded_zero_tim(fn, key, *, m, hidden, vocab, mesh):
  """Pre-padded output == `zero_tim` on the unpadded `W`, bitwise."""
  kw = dict(m=m, hidden=hidden, vocab=vocab, mesh=mesh)
  got = jax.jit(fn)(*make_args_prepadded(key, **kw))
  want = jax.jit(functools.partial(zero_tim_logprobs, mesh=mesh))(
      *make_args(key, **kw)
  )
  return {
      'eq_unpadded_zero_tim': op_bench_lib.bitwise_equal(
          jax.device_get(got), jax.device_get(want)
      )
  }


def cases(
    *,
    ms: Sequence[int] = op_bench_lib.M_DECODE + op_bench_lib.M_PREFILL,
    dims: HeadDims = QWEN3_8B_TP4,
    mesh_case: bool = True,
    single_device: bool = True,
    full_v_max_m: int | None = FULL_V_1DEV_MAX_M,
    invariance: bool = True,
    prepadded_w: bool = True,
) -> list[op_bench_lib.OpCase]:
  """LM head + target log-prob cases (see module docstring)."""
  out = []
  on_tpu = _on_tpu()
  if mesh_case:
    mesh = op_bench_lib.tp_mesh(dims.tp)
    impls = [
        op_bench_lib.Impl(
            op_bench_lib.ZERO_TIM,
            functools.partial(zero_tim_logprobs, mesh=mesh),
        ),
        op_bench_lib.Impl('xla', functools.partial(xla_logprobs, mesh=mesh)),
        op_bench_lib.Impl(
            'zt_head+xla_logprob',
            functools.partial(zero_tim_head_xla_logprobs, mesh=mesh),
        ),
        op_bench_lib.Impl(
            'xla_head+zt_logprob',
            functools.partial(xla_head_zero_tim_logprobs, mesh=mesh),
        ),
    ]
    if on_tpu:
      impls.append(
          op_bench_lib.Impl(
              'tokamax_mosaic_tpu_vp',
              functools.partial(tokamax_vocab_parallel_logprobs, mesh=mesh),
          )
      )
    for m in ms:
      kw = dict(m=m, hidden=dims.hidden, vocab=dims.vocab, mesh=mesh)
      out.append(
          op_bench_lib.OpCase(
              op='lm_head_logprob',
              label=_label(m),
              make_args=functools.partial(make_args, **kw),
              impls=tuple(impls),
              grad_argnums=(0, 1),
              mesh=mesh,
              invariance=(
                  functools.partial(_batch_invariance, **kw)
                  if invariance
                  else None
              ),
              reference=_reference if m <= REFERENCE_MAX_M else None,
              note=(
                  f'{_label(m)}: TP={dims.tp}, W [{dims.hidden}, {dims.vocab}]'
                  f' vocab-sharded ({dims.vocab // dims.tp}/rank). zero_tim'
                  ' head = fixed_lm_head (M<256 padded to a pow2 row bucket'
                  ' >= 8, M>256 lax.map over 256-row chunks; 256x256 N/K'
                  ' tiles). Its cost is ~ceil(M/256) x ~1.1 ms on v5p: every'
                  ' chunk re-streams the whole W shard through the Pallas'
                  " matmul (~24% of MXU peak) and re-runs padded_matmul's"
                  ' jnp.pad of W (XLA sinks it into the loop body), after a'
                  ' once-per-call row-major copy of the column-major'
                  ' (37984 % 128 != 0) W shard; zt_head+xla_logprob /'
                  ' xla_head+zt_logprob split the gap.'
                  ' tokamax_mosaic_tpu_vp = bench wrapper (public'
                  ' tokamax Op fwd with lse residual + its VJP kernel per'
                  ' rank, TP combine in shard_map), rows padded to M%8.'
              ),
          )
      )
      if prepadded_w:
        v_local = dims.vocab // dims.tp
        n_pad = zero_tim_padded_vocab_local(v_local, dims.hidden)
        out.append(
            op_bench_lib.OpCase(
                op='lm_head_logprob_prepadded_w',
                label=_label(m),
                make_args=functools.partial(make_args_prepadded, **kw),
                impls=(
                    op_bench_lib.Impl(
                        op_bench_lib.ZERO_TIM,
                        functools.partial(
                            zero_tim_prepadded_logprobs,
                            mesh=mesh,
                            v_local=v_local,
                        ),
                    ),
                ),
                grad_argnums=(0, 1),
                mesh=mesh,
                invariance=functools.partial(_matches_unpadded_zero_tim, **kw),
                note=(
                    f"{_label(m)}: zero_tim with each rank's W shard stored"
                    ' pre-padded'
                    f' {v_local} -> {n_pad} cols (no per-call jnp.pad in'
                    ' padded_matmul); compare with lm_head_logprob/zero_tim'
                ),
            )
        )
  if single_device:
    impls = [
        op_bench_lib.Impl(
            op_bench_lib.ZERO_TIM,
            functools.partial(zero_tim_logprobs, mesh=None),
        ),
        op_bench_lib.Impl('xla', functools.partial(xla_logprobs, mesh=None)),
    ]
    if on_tpu:
      impls.append(
          op_bench_lib.Impl(
              'tokamax_mosaic_tpu',
              functools.partial(tokamax_logprobs, implementation='mosaic_tpu'),
          )
      )
    impls.append(
        op_bench_lib.Impl(
            'tokamax_chunked_xla',
            functools.partial(tokamax_logprobs, implementation='chunked_xla'),
        )
    )
    for vocab, max_m in (
        (dims.vocab // dims.tp, None),
        (dims.vocab, full_v_max_m),
    ):
      for m in ms:
        if max_m is not None and m > max_m:
          continue
        kw = dict(m=m, hidden=dims.hidden, vocab=vocab, mesh=None)
        out.append(
            op_bench_lib.OpCase(
                op=f'lm_head_logprob_1dev_v{vocab}',
                label=_label(m),
                make_args=functools.partial(make_args, **kw),
                impls=tuple(impls),
                grad_argnums=(0, 1),
                reference=_reference if m <= REFERENCE_MAX_M else None,
                note=(
                    f'{_label(m)}: single device, unsharded W'
                    f' [{dims.hidden}, {vocab}]; public tokamax API as-is'
                    ' (no vocab-parallel mode), rows padded to M%8.'
                ),
            )
        )
  return out
