# Zero-TIM with HiJAX

<!--* freshness: { owner: 'yatlas' reviewed: '2026-11-05' } *-->

Zero-TIM (zero training-inference mismatch) makes the RL sampler and trainer
compute bit-identical log-probs for the same tokens. They are different XLA
programs, so XLA would otherwise round the same token's log-prob differently
in each: it picks per program the order in which a contraction or a sum adds
its terms, within a chip and across chips, and whether a division by a
constant becomes a multiplication by its rounded reciprocal.

## Usage

Wrap the jitted function whose log-probs must match:

```python
@functools.partial(jax.jit, static_argnames=...)
@intercept.canonicalize_fn
def compute_per_token_logps(graphdef, state, ...):
  ...  # Stock model code.
```

Tunix wraps two functions: the trainer's `rl.common.compute_per_token_logps`
and the sampler's `ModelRunner._model_step_fn` (which also runs each step of
the decode loop). The model code itself stays stock. `canonicalize_fn` runs on
TPU, and leaves the function as it is on other backends unless called with
`interpret=True` (tests).

## How it works

`canonicalize_fn` traces the function to a jaxpr and evaluates it with an
interpreter (`intercept.py`) that rebinds each equation as it is, except the
order-sensitive ones, which it replaces with canonical ops (`primitives.py`):

| Equation                                | Canonical op                     |
| --------------------------------------- | -------------------------------- |
| `dot_general` without batch dimensions  | `canon_dot_general`, or one `canon_multi_dot` for dots that share an input and a sharded contraction axis |
| `reduce_sum` (floating-point)           | `canon_sum`                      |
| `broadcast_in_dim` of a TP-sharded vector | `canon_replicate` first        |
| float `div` by a constant               | `canon_div`                      |

Their bits do not depend on the program, the batch or the mesh:

*   Contractions split K into 8 blocks whatever the mesh. A Pallas kernel
    rounds each block's partial to the output dtype and sums the partials by a
    fixed binary tree; chips holding some of the blocks sum their sub-tree,
    and fixed-order collectives sum the rest (`utils/dot_utils.py`,
    `utils/reduce_utils.py`). The backward pass is XLA's.
*   Sums add slices in a fixed binary tree (`utils/sum_utils.py`).
*   Constant divisors go behind an optimization barrier, before their
    broadcast, so XLA divides in every program (`utils/common.py`).

Higher-order equations are canonicalized recursively: `jit` and
`custom_jvp_call` bodies inline, `remat`, `scan`, `while` and `cond` with
canonical bodies. Anything else that holds a contraction or a sum the
interpreter cannot reach (e.g. inside a `custom_vjp`) raises.

Operand shardings are propagated by XLA (Shardy) into the `custom_partitioning`
canonical ops, on meshes with Auto axes only. They only pick how the canonical
ops move data.

XLA must run with `--xla_allow_excess_precision=false`, so that it rounds
bf16 values where the program does in every program. And the trainer's
attention must be the canonical splash kernel: Gemma 4 runs it with
`use_flash_attention=True` on sequences at least `flash_attention_block_size`
long, and otherwise falls back to einsum attention, which `canonicalize_fn`
leaves as it is.

Outside this package, Zero-TIM also needs the trainer's and the sampler's
attention kernels to update their online softmax over the same 256-wide KV
chunks, in the same order and precision, and to normalize by an exact division:
Gemma 4 runs Tokamax splash attention, and `paged_attention` Tokamax ragged
paged attention, in their canonical mode (`online_update_size=256`). The trainer
also rolls left-padded rows to the left, as the sampler's paged KV cache lays
them out.
