# Zero-TIM with HiJAX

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
TPU and raises `ValueError` on other backends when enabled.

## How it works

`canonicalize_fn` traces the function to a jaxpr and evaluates it with an
interpreter (`intercept.py`) that rebinds each equation as it is, except the
order-sensitive ones, which it replaces with canonical ops (`primitives.py`):

| Equation                               | Canonical op        |
| -------------------------------------- | ------------------- |
| `dot_general` without batch dimensions | `canon_dot_general` |
| `reduce_sum` (inexact)                 | `canon_sum`         |
| `cumsum` (inexact)                     | `canon_cumsum`      |
| `div` (inexact)                        | `canon_div`         |

Their bits do not depend on the program, the batch or the mesh:

*   Contractions split `K` into `k_blocks(K)` blocks (up to 8, a power of two
    determined by `K` alone) whatever the mesh. A Pallas kernel rounds each
    block's partial to the output dtype and sums the partials by a fixed binary
    tree; chips holding some of the blocks sum their sub-tree, and fixed-order
    collectives sum the rest (`utils/dot_utils.py`, `utils/reduce_utils.py`,
    `utils/sharded_dot.py`). The backward pass uses native XLA `lax.dot_general`.
*   Sums add slices in an $O(\log n)$ fixed binary tree (`utils/sum_utils.py`).
*   `cumsum` uses `lax.associative_scan` so every element sums in the same order.
*   Inexact divisors go behind `lax.optimization_barrier` so XLA does not
    rewrite `x / c` as `x * (1 / c)` differently across programs.

Higher-order equations are canonicalized recursively: `jit`, `remat`, `scan`,
`while`, `cond`, `eval_jaxpr`, `custom_jvp_call` (preserving its tangent rule),
and `custom_vjp_call` (preserving its backward rule). Any other order-sensitive
inexact primitive without a canonical rule raises `NotImplementedError`.

Operand shardings are propagated by XLA (Shardy) into the `custom_partitioning`
canonical ops, on meshes with Auto axes only. They only pick how the canonical
ops move data.

`canonicalize_fn` scopes `xla_metadata(allow_excess_precision=False)` around
canonicalized ops (and `--xla_allow_excess_precision=false` can also be set
process-wide). For attention, Zero-TIM matches the trainer's Tokamax Splash
Attention and the sampler's vendored Tokamax Batched RPA using the same
MXU-width online-softmax KV compute chunk size and `o * (1.0 / l)`
normalization.
