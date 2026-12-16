# Zero-TIM Kernels

Batch-invariant, fixed-reduction-order Pallas TPU kernels and model contracts
for **zero training-inference mismatch** (**Zero-TIM**) in
RL post-training (`tunix/experimental/zero_tim_kernel`).

In on-policy RL (GRPO, PPO), the learner recomputes the log-probability of every
sampled token and divides it by the sampler's log-probability (the importance
ratio). On a stock JAX/XLA stack, the two differ in the low-order bits because
the rollout engine and the learner compile and execute *different programs* over
the same weights—with different batch sizes, sequence lengths (`T=1` decode vs.
prefill), padding buckets, operator fusions, activation-checkpointing boundaries,
and collective reductions.

This implementation removes every source of numerical drift across the
entire Transformer forward and log-probability scoring pipeline so that:

```
A (sampler logprob) == B (engine re-scoring) == C (learner forward)
```

holds **bitwise** (`max |diff| == 0.0`) for every token, independent of batch
composition, row position, padding bucket, and whether the program is KV-cached
decode, cacheless prefill, training forward, or training `forward + backward`
(`jax.value_and_grad`). The backward pass only needs to be a valid gradient of
that exact forward primal.

---

## Summary of Root Causes (`R1`–`R5`)

*   **`R1` — Tensor-Parallel (TP) reduction order (`fixed_order_reduce`)**:
    `bfloat16` addition is non-associative. Stock XLA ring `all-reduce` (`psum`)
    sums TP partials in a rank- and row-position-dependent order across
    contract-parallel projections (`o_proj`, `down_proj`). Fix: enforce a single
    canonical association order `((p0 + p1) + p2) + p3` on every rank, for every
    row, in every program (`RING`, `GATHER`, and `SCATTER` modes are bitwise
    identical).
*   **`R2` — Attention block sizes and batch distribution (`rpa_canonical`, `canon_attention`)**:
    Stock Ragged Paged Attention (RPA v3) selects tuned block sizes by shape and
    clamps them by decode concurrency, while stock model code switches between
    dense `einsum` (`seq_len == 1`) and Flash/Splash attention (`seq_len > 1`),
    changing the online-softmax rescale points. Fix: pin
    `(bq_sz, bkv_sz, bq_csz, bkv_csz) = (128, bkv_sz, 128, 512)` (default
    `bkv_sz = 512`, any multiple of 512), force the mixed batch distribution
    `[0, 0, B]` (with minimal idle `d_block_sizes = (1, 512, 1, 512)`), and pad
    token rows to `MIN_TOKEN_BUCKET = 256` (or run the standalone fixed-tile
    `flash_fwd_pallas` kernel with 512-key blocks and 128-key sub-blocks).
*   **`R3` — Forward vs. Forward+Backward XLA excess precision (`fixed_order_reduce.hard_round`)**:
    Under the TPU default `--xla_allow_excess_precision=true`, XLA elides
    intermediate `f32 -> bf16` truncations differently when an activation is
    consumed by a backward graph or saved at a `jax.checkpoint` boundary. Fix:
    every Pallas kernel stores `bf16` explicitly at exit, and every XLA glue
    boundary (TP-sum add chains, RoPE `sin`/`cos` and rotations, residual adds)
    rounds explicitly via `jax.lax.reduce_precision(x, 8, 7)`
    (`hard_bf16_add`, `hard_round`, `hard_upcast`).
*   **`R4` — Differentiable inference attention (`rpa_diff_chunked`,
    `rpa_canonical`)**:
    The inference engine's Pallas RPA v3 kernel has no native autodiff VJP rule,
    yet the learner must execute the exact same forward kernel. Fix: wrap the
    verbatim engine forward kernel in a `jax.custom_vjp` whose backward pass
    differentiates a pure-JAX replica per sequence window and routes the paged
    KV-cache cotangent through a collision-free written-slot mask.
*   **`R5` — Large-vocabulary log-softmax reduction tree (`canonical_logsoftmax`)**:
    Across large vocabularies (e.g., `V = 151,936`), XLA chooses different
    `max` and `sum(exp)` reduction trees depending on the row count `M` and TP
    sharding. Fix: a two-stage Pallas normalizer over fixed `VOCAB_TILE = 1024`
    column tiles with compact left-to-right tile combination, flag-proof `f32`
    subtraction, arbitrary `M >= 1` support (`bf16` or `f32`), and TP
    vocab-parallel Stage 1 with 1024-column neighbor halo alignment admitting
    `V = 151,936` at `TP = 2 / 4 / 8`.

---

## End-to-End Op-by-Op Architecture

Using Qwen3 (`tunix.models.qwen3.model.Qwen3` and its canonical counterpart
`bench/qwen3/qwen3_model_canon.py:Qwen3Canon`) as the reference Transformer
pipeline, the table below maps every operation in the model stem, `DecoderLayer`
(`Op 0`–`Op 11`), and model tail (`Op T1`–`Op T4`) to its
`tunix/experimental/zero_tim_kernel` implementation and unit tests.

| Stage | Op ID | Operation | Drift Source in Stock Stack | `tunix/experimental/zero_tim_kernel` Implementation | Unit Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stem** | **Op H1** | `embedder.encode` (Vocab-Parallel Lookup) | `act_btd` TP sharding mismatch (`R3`) | `CanonEmbedder.encode` (`input_embedding[(x_ids,)]` + replicated `act_btd`) | `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 0** | Remat / Checkpoint Boundaries (`NONE`/`BLOCK`/`DECODER`) | XLA excess-precision `f32 -> bf16` elision across checkpoint boundaries (`R3`) | `fixed_order_reduce.py` (`hard_round`, `hard_upcast`), `CanonDecoderLayer` | `fixed_order_reduce_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 1** | `input_layernorm` (Pre-Attention RMSNorm) | Feature-axis `mean(x^2)` tree order & `div`/`rsqrt` fusion vary with `M` | `pallas_rmsnorm.py`, `pallas_norm_matmul.py`, `canonical_vjp.py` | `pallas_rmsnorm_test.py`, `pallas_norm_matmul_test.py`, `canonical_vjp_test.py` | Complete |
| **Layer** | **Op 2** | `q_proj`, `k_proj`, `v_proj` (Column-Parallel Matmul) | MXU tiling, K-split, and operand order vary with `M = B * T` | `pallas_matmul.py`, `padded_matmul.py`, `model_contracts.py`, `canonical_vjp.py` | `pallas_matmul_test.py`, `padded_matmul_test.py`, `model_contracts_test.py` | Complete (TP) |
| **Layer** | **Op 3** | `q_norm`, `k_norm` (Per-Head QK RMSNorm) | Shape-dependent fusion with QKV matmul and RoPE; weight sharding | `pallas_qk_norm_rope.py` (fused `head_dim=128`), `pallas_rmsnorm.py` (`BF = 128`) | `pallas_qk_norm_rope_test.py`, `pallas_rmsnorm_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 4** | `apply_rope` (Rotary Position Embedding) | Asymmetric FMA selection, `sin`/`cos` excess precision, `T=1` vs `T=64` VPU layout | `pallas_qk_norm_rope.py` (fused), `apply_rope_canonical_qk` fallback (`ROPE_PAD_ROWS=64`, FMA barriers, `hard_round`) | `pallas_qk_norm_rope_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 5** | KV Cache Update & Paged Layout | Unwritten cache slots (`index >= kv_len`) vs. cacheless trainer tensor | `rpa_diff_chunked.py`, `bench/qwen3/rpa_backend.py`, `bench/qwen3/canon_attention.py` | `rpa_diff_chunked_test.py`, `rpa_backend_test.py`, `canon_attention_test.py` | Complete |
| **Layer** | **Op 6** | Core Attention | Decode vs. prefill algorithm switch; dynamic RPA block sizes (`R2`, `R4`) | `rpa_canonical.py`, `rpa_diff_chunked.py`, `bench/qwen3/canon_attention.py` | `rpa_canonical_test.py`, `rpa_diff_chunked_test.py`, `canon_attention_test.py` | Complete |
| **Layer** | **Op 7** | `o_proj` (Row-Parallel Matmul + TP All-Reduce) | Local contraction varies with `M`; ring `all-reduce` is non-associative (`R1`) | `padded_matmul.py` + `fixed_order_reduce.py` (`GATHER` / `SCATTER`) | `fixed_order_reduce_test.py`, `padded_matmul_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 8** | Pre-MLP Residual Add (`x + attn_out`) | Upstream `f32` accumulator fused into residual add in `Fwd` vs `Fwd+Bwd` (`R3`) | `fixed_order_reduce.py` (`hard_upcast`, `hard_round`), `_residual_add` | `fixed_order_reduce_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Layer** | **Op 9** | `post_attention_layernorm` (Post-Attention RMSNorm) | Same as **Op 1** (feature-axis reduction & fusion drift) | `pallas_rmsnorm.py`, `pallas_norm_matmul.py`, `pallas_gate_up_swiglu.py`, `canonical_vjp.py` | `pallas_rmsnorm_test.py`, `pallas_norm_matmul_test.py`, `pallas_gate_up_swiglu_test.py` | Complete |
| **Layer** | **Op 10A** | Dense `MLP`: `gate_proj`/`up_proj` $\to$ `SwiGLU` $\to$ `down_proj` | Matmul `M`-dependent tiling, `silu(gate) * up` epilogue/prologue fusion, TP sum (`R1`) | `pallas_gate_up_swiglu.py`, `padded_matmul.py`, `pallas_swiglu.py`, `fixed_order_reduce.py` | `pallas_gate_up_swiglu_test.py`, `pallas_swiglu_test.py`, `padded_matmul_test.py` | Complete (TP) |
| **Layer** | **Op 10B** | `MoELayer` (Router `top_k` + `megablox.gmm`) | Discrete router `top_k` flips & batch-dependent `gmm` group tiling | `moe/` (`moe_block`: router, dispatch, expert FFN, combine, backward; full-K dots via `full_k_dot.py`). `CanonDecoderLayer` still falls back to stock `MoELayer` | `moe/moe_block_test.py` | Block available; Canon wiring follow-up |
| **Layer** | **Op 11** | Post-MLP Residual Add (`residual + mlp_out`) | Same as **Op 8** (`f32` fusion across layer boundary, `R3`) | `fixed_order_reduce.py` (`hard_upcast`, `hard_round`), `_residual_add` | `fixed_order_reduce_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Tail** | **Op T1** | `final_norm` (Final Layer RMSNorm) | Fusion drift between final residual add (**Op 11**) and LM head (**Op T2**) | `pallas_rmsnorm.py`, `CanonRMSNorm` | `pallas_rmsnorm_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Tail** | **Op T2** | `compute_final_logits` (Tied `embedder.decode` / Untied `lm_head`) | `M` spans `1..256` (decode) vs `1024..4096` (trainer); non-256 `V/TP` tail | `fixed_lm_head.py` (single wide-tile launch over all rows: adaptive `BM in {8..256}` and `BN = 1024` for `M <= 256`, `BM = 512` and `BN = 1152` for `M > 256`, `k_steps = 16`, `bf16` output) | `fixed_lm_head_test.py`, `qwen3_model_canon_test.py` | Complete (TP) |
| **Tail** | **Op T3** | `log_softmax` & `token_logprobs` (`R5`) | `V = 151,936` reduction tree varies with `M` & TP sharding | `canonical_logsoftmax.py` (2-stage `VOCAB_TILE = 1024` normalizer + halo-aligned vocab-parallel TP) | `canonical_logsoftmax_test.py`, `qwen3_model_canon_test.py` | Complete |
| **Tail** | **Op T4** | Token Sampling & Temperature Contract | Inconsistent `bf16`/`f32` cast or temperature division before `log_softmax` | `_forward_sample` & `next_token_logprobs` (`bench/qwen3/qwen3_model_canon.py`) | `qwen3_model_canon_test.py` | Complete |

---

## Detailed Op-by-Op Walkthrough

### 1. Model Stem

#### Op H1 — Vocab-Parallel Embedding Lookup (`embedder.encode`)

*   **Why Stock Drifts**: Under mixed precision (`param_dtype=float32`) or
    varying `act_btd` sharding specs (`None if is_sampling else 'tp'`), XLA
    reorders the `f32 -> bf16` cast and splits the residual stream across TP.
*   **Implementation (`CanonEmbedder.encode`)**:
    *   Because each token ID belongs to at most one TP vocabulary shard (other
        shards contribute exact `+0.0`, and `+0.0 + x == x` in IEEE-754), native
        GSPMD `input_embedding[(x_ids,)]` is already reduction-order invariant.
    *   The residual stream `act_btd` is kept replicated along the hidden
        dimension `D` (`P(None, None, None)`) in both sampling and training so
        downstream layer norms never split their feature reduction across TP.
*   **Tests**: `qwen3_model_canon_test.py`.

---

### 2. Transformer `DecoderLayer` (`Op 0`–`Op 11`)

#### Op 0 — Activation Rematerialization & Rounding Boundaries (`RematConfig`)
*   **Why Stock Drifts**: Sampler forward passes run without backward consumers,
    whereas learner passes wrap `Attention`, `MLP`, or `DecoderLayer` in
    `jax.checkpoint` (`RematConfig.NONE`, `BLOCK`, `DECODER`). With
    `--xla_allow_excess_precision=true`, XLA keeps `bf16` operations in `f32`
    registers inside fusions unless forced to materialize a `bf16` tensor at a
    checkpoint boundary (`R3`).
*   **Implementation (`fixed_order_reduce.py`, `CanonDecoderLayer`)**:
    *   Every Pallas kernel writes `bf16` outputs explicitly at kernel exit.
    *   `fixed_order_reduce.hard_round` and `hard_upcast` invoke
        `jax.lax.reduce_precision(x, 8, 7)` at every XLA glue boundary so
        `RematConfig.NONE`, `BLOCK`, and `DECODER` produce the exact same
        forward bits under both default and strict XLA precision flags.
*   **Tests**: `fixed_order_reduce_test.py`, `qwen3_model_canon_test.py`
    (`test_zero_tim_decode_vs_prefill_and_batch_and_fwdbwd_bitwise`,
    `test_param_grads_match_stock_tp4`).

#### Op 1 & Op 9 — Pre-Attention & Post-Attention RMSNorm (`input_layernorm`, `post_attention_layernorm`)

*   **Why Stock Drifts**: `jnp.mean(x_f32**2, axis=-1)` changes its VPU tree
    reduction order and `div` vs. `rsqrt` fusion when the flattened token row
    count `M = B * T` changes between decode (`T=1`) and prefill (`T=L`).
*   **Implementation (`pallas_rmsnorm.py`, `pallas_norm_matmul.py`, `fused_tiles.py`, `canonical_vjp.py`)**:
    *   `pallas_rmsnorm.rmsnorm`: pads `M` to a multiple of `BM = 8` (selecting
        row tiles up to `gcd(mp, 256)` for `F <= 4096`), accumulates
        sum-of-squares in `f32` over fixed `BF = 128` feature blocks strictly
        left to right (`i = 0, 1, ..., D/128 - 1`), multiplies by
        `lax.rsqrt(acc / D + eps)` and `bf16`-aligned `gamma` in `f32`, and
        stores `bf16` once.
    *   `pallas_norm_matmul.norm_matmul` / `norm_matmul_parts`: fuses the exact
        `pallas_rmsnorm` prologue into VMEM scratch inside the downstream
        projection kernel using VMEM-budgeted bitwise-neutral tiles from
        `fused_tiles.plan` (`block_m` up to `512`, `block_n` up to `1536`,
        `k_steps` up to `4`), eliminating one `[M, D]` HBM round-trip per norm
        site while remaining 100% bitwise identical to
        `pallas_rmsnorm -> pallas_matmul`. For QKV,
        `canonical_vjp.fused_norm_matmul_split` (`norm_matmul_parts`) writes
        each projection directly without concatenating `[W_q | W_k | W_v]` or
        slicing outputs, and uses per-part plain-dot pullbacks in the backward.
    *   `canonical_vjp.rmsnorm`: wraps the Pallas forward primal with a
        `plain_rmsnorm` backward pass so `Fwd` and `Fwd+Bwd` share the exact
        same forward kernel.
*   **Tests**: `pallas_rmsnorm_test.py`, `pallas_norm_matmul_test.py`,
    `fused_tiles_test.py`, `canonical_vjp_test.py`.

#### Op 2 — Q / K / V Linear Projections (`q_proj`, `k_proj`, `v_proj`)

*   **Why Stock Drifts**: Stock `jnp.einsum` / `jnp.dot` selects different MXU
    tile sizes, split-`K` factors, and operand orderings (`a @ b` vs.
    `(b.T @ a.T).T`, which are not bitwise equal on TPU MXU) depending on
    `M = B * T`.
*   **Implementation (`pallas_matmul.py`, `padded_matmul.py`, `pallas_norm_matmul.py`, `model_contracts.py`, `canonical_vjp.py`)**:
    *   `pallas_matmul.matmul`: fixes the contraction sub-block width to
        `dot_k` (default `BK = 256`) accumulated left to right in `f32` with a
        single `bf16` store at the final `K` step (default `BM = 128, BN = 256`;
        `block_m`, `block_n`, and `block_k` are bitwise neutral).
    *   `model_contracts.py` & `padded_matmul.matmul`: enforces per-model,
        per-TP tile contracts (`round_up(K, block_k)` zero-padding; an
        unaligned `N` runs a partial last `block_n` column block instead of a
        padded weight copy, bitwise the same in-bounds columns), skips no-op
        weight padding when `K` is already aligned, pads small decode row
        counts (`M < 128`) to their smallest adaptive row bucket in
        `{8, 16, 32, 64, 128}`, and promotes large contract-tile matmuls to
        wider tiles (`WIDE_BLOCK_M = 512`, `k_steps <= 4`) via `matmul_tiles`
        on validated TPU chips. `transpose_rhs` runs the kernel on `y.T`
        (`[N, K]` tiles, both minor dims contracted, bitwise identical) for
        column-major weights.
    *   `canonical_vjp.matmul` / `fused_matmul` / `fused_norm_matmul_split`:
        binds the Pallas forward kernel as the primal with plain-dot custom VJP
        backward passes (`plain_matmul_pullback`); `Qwen3Canon` fuses Q/K/V
        (and `input_layernorm` when `use_canon_norm_matmul` is enabled) into
        one launch via `fused_norm_matmul_split` (or `fused_matmul` without
        norm fusion).
*   **Tests**: `pallas_matmul_test.py`, `padded_matmul_test.py`,
    `model_contracts_test.py`, `canonical_vjp_test.py`.

#### Op 3 — Per-Head Q / K RMSNorm (`q_norm`, `k_norm`)

*   **Why Stock Drifts**: Normalizing each head of dimension `H = 128` in stock
    JAX fuses differently with upstream QKV projections and downstream RoPE
    between `T=1` decode and `T=L` prefill.
*   **Implementation (`pallas_qk_norm_rope.py`, `pallas_rmsnorm.py`)**:
    *   **Default fused path (`head_dim == 128`, `use_canon_rmsnorm` and
        `use_canon_rope` both on)**: `pallas_qk_norm_rope` fuses `q_norm`,
        `k_norm`, and RoPE into one Pallas launch over `[tokens, heads * 128]`
        rows with a Pallas backward (`qk_norm_rope_bwd`).
    *   **Fallback path (other geometries or independent ablations)**:
        `_canon_rmsnorm_nd` flattens `[B_local, T, N_local, H]` inside each
        `(data_axes, 'tp')` shard via `jax.shard_map` and runs
        `pallas_rmsnorm.rmsnorm` (`BF = 128` covers `H = 128` in one feature
        block).
*   **Tests**: `pallas_qk_norm_rope_test.py`, `pallas_rmsnorm_test.py`,
    `qwen3_model_canon_test.py`.

#### Op 4 — Rotary Position Embedding (`apply_rope`)

*   **Why Stock Drifts**: Even without a reduction axis, stock RoPE
    (`first * cos - second * sin`, `second * cos + first * sin`) drifts on TPU
    for three reasons:
    1.  XLA asymmetrically fuses one product into an FMA (`fmsub`/`fmadd`,
        single rounding) while keeping the other as `mul` (double rounding),
        and flips which term gets the FMA between `Fwd` and `Fwd+Bwd`;
    2.  `sin`/`cos` `f32 -> bf16` rounding is elided under excess precision;
    3.  TPU VPU sublane vectorization of `jnp.sin`/`jnp.cos` changes between
        `T=1` decode and `T=64` prefill unless the sequence dimension is padded
        to a fixed multiple of 64 rows.
*   **Implementation (`pallas_qk_norm_rope.py`, `apply_rope_canonical_qk`)**:
    *   **Default fused path (`head_dim == 128`)**: `pallas_qk_norm_rope`
        computes shared `(cos, sin)` tables once via `rope_tables` (padding
        positions to a multiple of `TABLE_PAD_ROWS = 64`) and executes per-head
        `q_norm`/`k_norm` + RoPE in a single Pallas launch (with Pallas
        backward `qk_norm_rope_bwd`).
    *   **Fallback XLA glue (`apply_rope_canonical_qk` in
        `bench/qwen3/qwen3_model_canon.py`)**: pads `T` up to a multiple of
        `ROPE_PAD_ROWS = 64`, applies `fixed_order_reduce.hard_round` /
        `hard_upcast` to `sin`, `cos`, inputs, and outputs, and places
        `jax.lax.optimization_barrier` on each of the four products
        (`first_half * cos`, `second_half * sin`, `second_half * cos`,
        `first_half * sin`) before addition/subtraction to prevent asymmetric
        FMA emission.
*   **Tests**: `pallas_qk_norm_rope_test.py`, `qwen3_model_canon_test.py`
    (`test_apply_rope_canonical_qk_matches_separate_calls`,
    `test_zero_tim_decode_vs_prefill_and_batch_and_fwdbwd_bitwise`).

#### Op 5 — KV Cache Update & Paged Layout (`rpa_backend`, `rpa_diff_chunked`, `canon_attention`)
*   **Why Stock Drifts**: The sampler writes into a pre-allocated dense or paged
    KV cache with unused trailing capacity (`index >= kv_len`), whereas the
    learner runs cacheless (`cache=None`) over `[B, T, KH, D]`. Any contribution
    from masked KV slots or unaligned KV blocks perturbs the online-softmax
    running state `(m, l, acc)`.
*   **Implementation (`rpa_diff_chunked.py`, `bench/qwen3/rpa_backend.py`, `bench/qwen3/canon_attention.py`)**:
    *   `rpa_backend` and `rpa_diff_chunked` map cacheless prefill, KV-cached
        sampler prefill, and single-token decode onto the same paged KV layout
        `[pages, page_size, KH, 2, D]` with explicit `kv_lens`.
    *   `canon_attention.flash_fwd_pallas` skips fully masked 128-key sub-blocks
        via a scalar-prefetched `block_map` and preserves `(m_prev, l_prev, acc_prev)`
        identically across masked trailing positions.
*   **Tests**: `rpa_diff_chunked_test.py`, `rpa_backend_test.py`,
    `canon_attention_test.py`.

#### Op 6 — Core Attention (`rpa_canonical`, `rpa_diff_chunked`, `canon_attention`)
*   **Why Stock Drifts**:
    1.  Stock Qwen3 guards Flash/Splash attention with
        `if self.config.use_flash_attention and seq_len > 1:`, running a dense
        `einsum` + full-sequence `softmax` for `seq_len == 1` decode and
        `SplashAttention` for `seq_len > 1` prefill/training;
    2.  Stock RPA v3 picks different `bkv_sz` compute blocks for decode vs.
        prefill (`R2`) and lacks an autodiff VJP rule (`R4`).
*   **Implementation**:
    *   **Engine RPA v3 Path (`rpa_canonical.py`, `rpa_diff_chunked.py`, `bench/qwen3/rpa_backend.py`)**:
        *   `rpa_canonical.canonical_block_size_kwargs`: pins
            `(bq_sz, bkv_sz, bq_csz, bkv_csz) = (128, bkv_sz, 128, 512)`
            (`bkv_sz % 512 == 0`, default `512`) on the active mixed path while
            giving the idle decode branch minimal `(1, 512, 1, 512)` blocks and
            omitting unused `p_block_sizes` when `force_mixed=True`.
        *   `rpa_canonical.force_mixed_distribution`: rewrites `distribution` to
            `[0, 0, total_seqs]` so 1-token decode executes the exact same mixed
            kernel path as multi-token prefill, padded to
            `CANONICAL_MIN_TOKEN_BUCKET = 256`.
        *   `rpa_diff_chunked`: provides a `jax.custom_vjp` wrapper whose
            forward pass invokes the engine's RPA v3 kernel verbatim and whose
            backward pass differentiates each sequence on its static
            `max_q_len` window with collision-free page-table cotangent routing.
    *   **Standalone Flash Pallas Path (`bench/qwen3/canon_attention.py`)**:
        *   `flash_fwd_pallas` & `flash_bwd_pallas`: fixed 128-row $\times$
            128-key `exp2` online-softmax tile program inside fixed 512-key
            blocks (`DEFAULT_ATTENTION_KV_BLOCK_SIZE = 512`,
            `FWD_KV_SUBBLOCK = 128`), guaranteeing identical bits for any query
            length, batch size, or cache capacity.
*   **Tests**: `rpa_canonical_test.py`, `rpa_diff_chunked_test.py`,
    `rpa_backend_test.py`, `rpa_backend_tpu_test.py`, `canon_attention_test.py`.

#### Op 7 — Attention Output Projection (`o_proj` — Row-Parallel + Cross-TP Reduction)
*   **Why Stock Drifts**: Each TP rank contracts its local head slice
    `N_local * H` and reduces across the `'tp'` axis via `lax.psum`. Stock XLA
    ring `all-reduce` rotates the accumulation start rank by row chunk (`R1`),
    and excess precision can keep intermediate partial sums in `f32` (`R3`).
*   **Implementation (`padded_matmul.py`, `fixed_order_reduce.py`)**:
    *   Computes each rank's local `bf16` partial via `padded_matmul.matmul`;
    *   Reduces across TP ranks in strict ascending rank order
        `((p0 + p1) + p2) + p3` via `fixed_order_reduce.fixed_order_tp_sum`
        (`RING`, `GATHER`, and `SCATTER` modes all round each step via
        `hard_bf16_add` and produce identical bits).
*   **Tests**: `fixed_order_reduce_test.py`, `padded_matmul_test.py`,
    `qwen3_model_canon_test.py`.

#### Op 8 & Op 11 — Residual Connections (`x + attn_out`, `residual + mlp_out`)
*   **Why Stock Drifts**: Under `--xla_allow_excess_precision=true`, XLA can fuse
    an upstream `f32` accumulator directly into `x + attn_out` or
    `residual + mlp_out` in a forward-only program while truncating to `bf16`
    first in `Fwd+Bwd` (`R3`).
*   **Implementation (`fixed_order_reduce.py`, `_residual_add`)**:
    *   Applies `hard_upcast` to both operands and `hard_round`
        (`lax.reduce_precision(x, 8, 7)`) to the sum at both residual sites.
*   **Tests**: `fixed_order_reduce_test.py`, `qwen3_model_canon_test.py`.

#### Op 10A — Dense MLP (`gate_proj` / `up_proj` $\to$ `SwiGLU` $\to$ `down_proj`)

*   **Op 10A.1 & 10A.2 (Default fused `gate_proj` / `up_proj` + `SwiGLU`)**:
    *   **Why Stock Drifts**: Matmul tiling varies with `M`, and XLA fuses
        `silu(gate) * up` into either the `gate`/`up` matmul epilogue or the
        `down_proj` prologue differently between `Fwd` and `Fwd+Bwd`.
    *   **Implementation (`pallas_gate_up_swiglu.py`, `fused_tiles.py`,
        `canonical_vjp.py`)**: when `use_canon_mlp_proj` and `use_canon_swiglu`
        are both enabled, `canonical_vjp.fused_gate_up_swiglu` runs one
        `pallas_gate_up_swiglu` launch (with optional **Op 9** RMSNorm prologue
        and VMEM-budgeted wide tiles from `fused_tiles.plan`), rounding each
        projection tile to `bf16` and evaluating
        `pallas_swiglu.canonical_swiglu` in VMEM so `[M, 2F]` projections are
        never written to HBM in inference. Under training
        (`optimize_remat=True`), `gate_up_swiglu_with_projections` emits
        `(gate, up)` as the VJP residual for the per-weight plain-dot
        pullbacks.
    *   **Unfused ablation path (`pallas_swiglu.py`, `pallas_norm_matmul.py`,
        `padded_matmul.py`)**: when `use_canon_mlp_proj` or `use_canon_swiglu`
        is toggled independently, `gate_proj`/`up_proj` run via
        `canonical_vjp.fused_norm_matmul` / `fused_matmul`, followed by the
        standalone `pallas_swiglu.swiglu` kernel
        (`allow_input_fusion=(False, False)`, adaptive row buckets `{8..128}`,
        `BF = 256`, `canonical_vjp.swiglu`).
*   **Op 10A.3 (`down_proj`)**:
    *   Uses `padded_matmul.matmul` (with `matmul_tiles` wide-tile promotion on
        validated TPU chips, zero-padding the contracted `F / TP` axis to a
        multiple of `BK = 256` when needed) followed by `fixed_order_reduce`
        (`GATHER` / `SCATTER` / `RING`) across TP.
*   **Tests**: `pallas_gate_up_swiglu_test.py`, `pallas_swiglu_test.py`,
    `padded_matmul_test.py`, `fixed_order_reduce_test.py`.

#### Op 10B — Mixture-of-Experts (`MoELayer`)
*   **Scope**: `CanonDecoderLayer` targets dense Transformer layers; when
    `config.num_experts is not None` it currently falls back to stock
    `qwen3_stock.MoELayer`. Wiring it to the MoE block below is a follow-up.
*   **MoE block (`moe/`)**: `moe_block(x_mid, h2, params, top_k=...)` takes the
    `f32` post-attention residual and the `bf16` post-norm rows and runs a
    Pallas router (full-K `f32` logits, top-k with the lowest index on ties,
    renormalised weights), a dropless per-expert SwiGLU FFN, and a combine in
    top-k rank order with one `bf16` rounding at the residual add. Every row's
    arithmetic is independent of the other rows, of the row tiles, and of the
    device that owns the expert, so decode, prefill, training forward and
    expert parallelism agree bit for bit (`moe/moe_block_test.py`). It is the
    block the megakernel (`tunix/experimental/megakernel`) uses.
*   **Different dot contract**: unlike the `block_k`-tiled `pallas_matmul` /
    `padded_matmul` used by the other ops, the MoE kernels use one full-K
    `f32`-accumulated dot per row (`full_k_dot.wdot`). The two contracts give
    different bits; a model must use the same one on its sampler and trainer.

---

### 3. Model Tail & RL Scoring (`Op T1`–`Op T4`)

#### Op T1 — Final RMSNorm (`final_norm`)
*   **Why Stock Drifts**: Same feature-axis reduction and fusion drift as **Op 1**
    and **Op 9**, situated between the final layer's residual add (**Op 11**)
    and the LM head (**Op T2**).
*   **Implementation (`pallas_rmsnorm.py`, `CanonRMSNorm`)**:
    *   Executes `pallas_rmsnorm.rmsnorm` (`BF = 128`) with a local shard-map VJP
        wrapper that avoids redundant cross-TP collectives on replicated
        activations.
*   **Tests**: `pallas_rmsnorm_test.py`, `qwen3_model_canon_test.py`.

#### Op T2 — Final Logits Projection (`compute_final_logits`: Tied `embedder.decode` & Untied `lm_head`)
*   **Why Stock Drifts**:
    1.  The token row count `M = B * T` spans two orders of magnitude between
        decode (`M = 1..256`), prefill scoring (`M = 256`), and learner training
        (`M = 1024..4096`), causing XLA to pick different MXU tilings and
        split-`K` trees;
    2.  Per-rank vocabulary shards `V / TP` (e.g., `151,936 / 4 = 37,984`,
        `37,984 % 256 = 96`) are not multiples of 256;
    3.  Upcasting `logits` to `f32` inside `compute_final_logits` allows XLA to
        elide the `bf16` rounding of the matmul accumulator in one program while
        keeping it in another.
*   **Implementation (`fixed_lm_head.py`)**:
    *   Runs ONE `pallas_matmul.matmul` launch over `[mp, K] @ [K, V / TP]`
        with `BK = 256` (the only tile in the numerics), wide bitwise-neutral
        tiles (the whole `K` per grid step as `k_steps = 16` `BK` sub-blocks
        added in ascending order, `block_m = 512` and `block_n = 1152` for
        `M > 256`, `block_n = 1024` for decode buckets), a partial last column
        block for the non-multiple `V / TP` tail (no per-call weight pad), the
        NT form on `W.T` when the weight shard is column-major for XLA (tied
        embedding, or `V / TP % 128 != 0`; no per-call relayout copy), and
        adaptive row buckets:
        *   **Small `M <= 256` (decode / scoring buckets)**: pads `M` to its
            smallest adaptive row bucket in `{8, 16, 32, 64, 128}` (for
            `M <= 128`) or `FIXED_M = 256` (for `128 < M <= 256`), runs the
            canonical kernel, and slices the first `M` rows.
        *   **Large `M > 256` (learner batches, e.g., `1024, 2048, 4096`)**:
            pads `M` to a multiple of the row block and runs the same launch;
            the backward is one plain-dot pullback over all rows.
    *   Returns explicit `bf16` logits so no `f32` logit copy is materialized in
        HBM and `bf16` rounding is never elided.
*   **Tests**: `fixed_lm_head_test.py`, `qwen3_model_canon_test.py`.

#### Op T3 — Canonical Log-Softmax & Gathered Token Log-Probs (`canonical_logsoftmax`)
*   **Why Stock Drifts**: Over `V = 151,936` columns, `jax.nn.log_softmax`
    compiles different `max` and `sum(exp)` reduction trees depending on `M` and
    TP sharding (`R5`). Furthermore, slicing `logits[:, :-1, :]` before scoring
    produces unaligned row counts `B * (T - 1)`.
*   **Implementation (`canonical_logsoftmax.py`)**:
    *   **Two-stage compact Pallas normalizer + flag-proof subtraction**:
        1.  `_tile_stage` (Stage 1): partitions the vocabulary into fixed
            `VOCAB_TILE = 1024` tiles (padding tail columns beyond `V` with
            `-inf` in-kernel) and accumulates compact
            `[rows, total_tiles]` per-tile `(tile_max, tile_sum)` summaries in
            `f32` VMEM scratch;
        2.  `_combine_rows` (Stage 2): combines all compact tile summaries
            strictly left to right into each row's scalar normalizer
            `global_max + log(global_sum)`. On a single device this runs in
            the last vocab step of the same launch; under TP the per-rank
            summaries are all-gathered and combined by `combine_kernel`;
        3.  `log_softmax` / `token_logprobs` / `gathered_logprobs`:
            `log_softmax` subtracts `normalizer[:, None]` from
            `hard_upcast(logits)`, whereas `token_logprobs` and
            `gathered_logprobs` subtract `normalizer` directly from the gathered
            target token logit without materializing the `[M, V]` `f32`
            log-probability tensor.
    *   **Arbitrary `M >= 1` & Native `bf16`/`f32`**: Accepts any positive row
        count `M` in `bf16` or `f32` directly without environment-variable gates
        or 256-row chunking.
    *   **Vocab-Parallel Halo Alignment (`V = 151,936` at `TP = 2 / 4 / 8`)**:
        `vocab_parallel_log_softmax` and `vocab_parallel_token_logprobs` run
        Stage 1 locally on each TP shard whenever `V / TP >= 1024` (and shard
        rows over `data_axes` when `fsdp > 1`). When `(V / TP) % 1024 != 0`, a
        single 1024-column neighbor halo exchange (`lax.ppermute`) aligns every
        rank onto the exact global 1024-column tiles, eliminating `[M, V]`
        all-gathers while remaining 100% bitwise identical to the unsharded
        normalizer. The realigned `[M, V/TP]` shard is never materialized:
        `_shifted_tile_stage` in `canonical_logsoftmax.py` assembles both
        interior and halo-boundary tiles in VMEM in a single Pallas launch by
        loading aligned 1024-column blocks of the unpadded shard plus the next
        block, rotating them by the rank's offset (`pltpu.roll`), and patching
        columns `>= v_local` from `next_head`, with no separate boundary
        window.
    *   **Token-column gradient**: The backward of
        `token_logprobs` / `vocab_parallel_token_logprobs` adds the cotangent at
        the target column with an iota-compare `where` (bitwise the same as the
        scatter-add it replaces), which XLA fuses into the `softmax * cotangent`
        elementwise pass instead of materializing an `f32` `[M, V/TP]` buffer.
*   **Tests**: `canonical_logsoftmax_test.py`,
    `canonical_logsoftmax_tpu_test.py` (compiled kernels, `TP = 2 / 4`),
    `qwen3_model_canon_test.py`.

#### Op T4 — Token Sampling & Temperature Contract (`_forward_sample`, `next_token_logprobs`)
*   **Why Stock Drifts**: Even when `compute_final_logits` is bitwise identical
    between sampler and learner, applying `logits / temperature` in different
    dtypes (`bf16` vs. `f32`) or slicing `logits[:, :-1, :]` before scoring
    causes `old_logprobs` and `new_logprobs` to diverge.
*   **Implementation (`bench/qwen3/qwen3_model_canon.py`)**:
    *   `_forward_sample` and `next_token_logprobs` score all `B * T` aligned
        rows through the exact same `compute_token_logprobs` contract over the
        `bf16` logits returned by `compute_final_logits`.
*   **Tests**: `qwen3_model_canon_test.py`
    (`test_zero_tim_decode_vs_prefill_and_batch_and_fwdbwd_bitwise`,
    `test_forward_sample_with_logits_is_the_sampler`,
    `test_p2_prefill_decode_train_bitwise_and_virtual_tp_tpu`).

---

## Package Layout

*   `pallas_matmul.py`: Fixed-contraction-order (`BK = 256`) `bf16` Pallas
    matmul with `f32` accumulation and a single `bf16` output store.
*   `pallas_rmsnorm.py`: Fixed-feature-block (`BF = 128`) left-to-right `f32`
    sum-of-squares Pallas RMSNorm and its bit-exact pure-JAX counterpart
    `canonical_rmsnorm`.
*   `pallas_swiglu.py`: Single-kernel Pallas `silu(gate) * up` with input fusion
    disabled, adaptive decode row buckets `{8, 16, 32, 64, 128}` (`BF = 256`),
    and a single `bf16` output store.
*   `pallas_norm_matmul.py`: Fused `pallas_rmsnorm` VMEM prologue +
    `pallas_matmul` (`norm_matmul` and multi-output `norm_matmul_parts` for
    split Q/K/V projections), bitwise equal to the two-kernel chain.
*   `pallas_gate_up_swiglu.py`: `Gate + Up` projection (optionally with the
    RMSNorm prologue) with a SwiGLU epilogue in VMEM: bitwise the
    `matmul -> matmul -> swiglu` chain without writing the `[M, 2F]`
    projections to HBM; `gate_up_swiglu_with_projections` also returns them as
    the VJP residual of the training forward.
*   `pallas_qk_norm_rope.py`: `q_norm / k_norm + RoPE` in one launch over
    `[tokens, heads * 128]` rows with shared `(cos, sin)` tables
    (`rope_tables`), plus its pure-JAX replica and `custom_vjp`.
*   `fused_tiles.py`: VMEM-budgeted bitwise-neutral tile planner (`block_m`,
    `block_n`, `group_n`, `k_steps`, `vmem_limit_bytes`) shared by the fused
    projection kernels and `padded_matmul`.
*   `model_contracts.py`: Per-model and per-TP tile contracts (`qwen1p7b`,
    `qwen4b`, `qwen8b`, `qwen32b` across `TP = 1, 2, 4, 8`).
*   `padded_matmul.py`: Adaptive decode row-bucket padding (`M < 128` ->
    `{8..128}`), `K` zero-padding, ragged-`N` (partial last column block), and
    wide-tile promotion (`matmul_tiles`) around `pallas_matmul`, optionally on
    the transposed weight.
*   `canonical_vjp.py`: `jax.custom_vjp` wrappers binding `pallas_matmul`,
    `pallas_rmsnorm`, `pallas_swiglu`, `pallas_norm_matmul`, and
    `pallas_gate_up_swiglu` as forward primals with plain XLA backward passes
    (`plain_matmul_pullback`, `plain_rmsnorm`), plus copy-free residual fused
    projection coats (`fused_matmul`, `fused_norm_matmul`,
    `fused_norm_matmul_split`, `fused_gate_up_swiglu`).
*   `fixed_order_reduce.py`: Axis-agnostic fixed rank-order
    (`((p0 + p1) + p2) + p3`) TP collectives (`RING`, `GATHER`, `SCATTER`) and
    explicit `bf16` rounding helpers (`hard_bf16_add`, `hard_round`,
    `hard_upcast`, `plain_add`).
*   `fixed_lm_head.py`: Local single-launch LM-head Pallas program
    (`fixed_m_lm_head_local`) with adaptive small-`M` row buckets
    (`{8..128, 256}`) and wide bitwise-neutral tiles over all learner rows.
*   `canonical_logsoftmax.py`: Fixed two-stage normalizer (both stages fused
    into one Pallas launch on a single device, tile summaries kept in VMEM),
    `log_softmax`, `token_logprobs`, `gathered_logprobs`, and halo-aligned
    TP `vocab_parallel_*` scoring (`VOCAB_TILE = 1024`) over arbitrary `M >= 1`
    in `bf16` or `f32`.
*   `rpa_canonical.py`: Configurable outer `bkv_sz` (`bkv_sz % 512 == 0`),
    minimal idle decode block sizes under `force_mixed=True`, 256-row token
    bucket, and scratch KV cache binding.
*   `rpa_diff_chunked.py`: Chunked-cache differentiable RPA v3 (`jax.custom_vjp`)
    multi-sequence ragged adapter (`make_diff_rpa_chunked_ragged`).
*   `rpa_diff.py`: Scratch KV-cache helpers re-exported by `rpa_canonical.py`,
    plus a reference-only prefill differentiable RPA v3 wrapper
    (`make_diff_rpa`; the active engine path uses `rpa_diff_chunked.py`).
*   `full_k_dot.py`: Full-K `f32`-accumulated dot (`wdot`) shared by the MoE
    kernels and the megakernel layer kernels.
*   `mesh.py`: `active_mesh`, the device mesh a kernel call runs under.
*   `moe/`: Mixture-of-experts block (`moe_block`, `MoeParams`): `router.py`,
    `dispatch.py` (expert-parallel row exchange), `expert_ffn.py`,
    `moe_decode.py` (decode-sized steps), `combine.py`, `moe_bwd.py`.
*   `test_utils.py`: Shared CPU test helpers (`exact_bf16`, `cosine_similarity`).
*   `bench/qwen3/`:
    *   `qwen3_model_canon.py`: `Qwen3Canon`, a drop-in counterpart of
        `tunix.models.qwen3.model.Qwen3` sharing its parameter tree with 11
        per-kernel `CanonKernelConfig` switches for Leave-One-Out and Add-One-In
        ablations.
    *   `canon_attention.py`: Standalone fixed-tile Pallas Flash Attention
        forward (`flash_fwd_pallas`) and flash backward (`flash_bwd_pallas`)
        kernels.
    *   `rpa_backend.py`: Dense $\leftrightarrow$ paged adapter running
        `Qwen3Canon`'s cacheless prefill, KV-cached prefill, and decode attention
        programs on the `tpu_inference` RPA v3 kernel.
    *   `qwen3_canon_benchmark.py`: Numeric invariance suite, drift-regime
        diagnostics, and latency / HBM scaling benchmarks.
    *   `op_bench/`: Per-op and end-to-end Qwen3-8B benchmarks comparing
        Zero-TIM against XLA and Tokamax baselines (`op_bench_lib.py`,
        `specs_dense.py`, `specs_head.py`, `specs_misc.py`, `e2e_bench.py`).

---

## Canonical Environment Switches

*   **`R1` (TP reduction mode)**: `CANON_FIXED_AR_GATHER=1` (and optionally
    `CANON_FIXED_AR_SCATTER=1` alongside `CANON_FIXED_AR_GATHER=1`; defaults to
    `RING` in `fixed_order_reduce`; `Qwen3Canon` selects `GATHER` for
    `M < 128`, `SCATTER` for `128 <= M < 2048`, and `COLLECTIVE_MATMUL` for
    `M >= 2048`).
*   **`R3` (Rounding boundaries)**: Pinned in code by default (`hard_bf16_add` /
    `hard_round` / `hard_upcast` in `fixed_order_reduce` and `Qwen3Canon`);
    `XLA_FLAGS=--xla_allow_excess_precision=false` is optional defense in depth.
*   **`R4` (Differentiable RPA)**: `CANON_VJP2_MAX_SEQS=1` (set to batch size
    `B` when unrolling multi-sequence ragged training batches in
    `rpa_diff_chunked.make_diff_rpa_chunked_ragged`).

---

## Usage

```python
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fixed_lm_head
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul

contract = model_contracts.get_contract("qwen8b")  # Qwen3-8B at TP=4.

# Column-parallel projection (Op 2 / Op 10A.1): fixed tiles and padding, differentiable.
forward = lambda a, b: padded_matmul.matmul(a, b, contract=contract)
y = canonical_vjp.matmul(x, w, forward=forward)

# Contract-parallel TP sum (Op 7 o_proj / Op 10A.3 down_proj) inside shard_map.
out_local = fixed_order_reduce.fixed_order_tp_sum(
    forward(h_local, w_down_local), axis_name="tp", count=tp_size)

# LM head (Op T2) and gathered token log-probs (Op T3) through one fixed program.
logits_local = fixed_lm_head.fixed_m_lm_head_local(
    hidden, lm_head_local,
    local_matmul=fixed_lm_head.canonical_local_matmul(contract))
logprobs = canonical_logsoftmax.gathered_logprobs(logits, token_ids)
```

For attention (**Op 6**), build the kernel call with
`rpa_canonical.canonical_block_size_kwargs(force_mixed=True)` and wrap it with
`rpa_diff_chunked.make_diff_rpa_chunked_ragged(kernel_fn, ...)` for training.

---

## Caveats

*   The bitwise guarantees are properties of the Mosaic TPU compilation of the
    kernels (with `shape_invariant_numerics=True`). CPU tests execute Pallas in
    `interpret=True` mode, which verifies shape/batch invariance, exactness on
    representable inputs, and collective identities (`RING == GATHER == SCATTER`),
    not physical TPU instruction bits.
*   The modules pin the `bf16` rounding of their own reductions
    (`fixed_order_reduce.hard_bf16_add` by default). Any glue a caller writes
    *between* kernels must also round explicitly at `bf16` boundaries via
    `fixed_order_reduce.hard_round` / `hard_upcast` (`lax.reduce_precision(x, 8, 7)`)
    or run with `--xla_allow_excess_precision=false`.
*   `CANON_VJP2_MAX_SEQS` bounds how many sequences the ragged RPA backward
    unrolls (default `1`): sequences beyond `CANON_VJP2_MAX_SEQS` receive zero
    gradient unless `CANON_VJP2_MAX_SEQS` is set to at least the per-step batch
    size `B`.
*   Requires JAX >= 0.8 (`jax.shard_map`, `jax.typeof`, `jax.enable_x64`).

---

## Running Tests

```shell
pytest tests/experimental/zero_tim_kernel/
```
