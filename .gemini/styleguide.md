# Tunix Code Review Style Guide

This guide is the single source of truth for open-source Tunix architectural
standards and code review criteria across automated Tunix PR and code reviewers
(including Gemini Code Assist).

---

## 1. Core Philosophy: JAX-Native & NNX-First

Tunix is a JAX-native post-training library for LLMs. Tunix principally uses NNX, a neural network library built on top of JAX. Please follow all common JAX and NNX patterns.

*   **Readability:** Code should be easy to understand for all maintainers and users.
*   **Maintainability:** Code should be easy to modify and extend.
*   **Modularity**
*   **Consistency**: Adherence to a consistent style across all projects. For example, adherence to naming and file structure conventions is crucial for predictability and maintainability.
*   **Reusability**: Try re-using components instead of re-writing.

---

## 2. Review Gates (Gates 1–5)

Evaluate every changed hunk against all applicable gates below. Verify every
claim, edge case, and error path against the post-change surrounding code and
existing callers rather than trusting PR description claims alone.

### Gate 1: Spec-Driven Correctness, Refactoring Safety & Architecture

1.  **Infer & Validate the Spec**: Reconstruct the problem, requirements, and
    non-regression constraints from the PR description, linked GitHub issues,
    and baseline code. Verify bug fixes resolve the root cause at the owning
    contract boundary rather than masking symptoms or adding workarounds.
2.  **Refactoring & Cross-Caller Compatibility**: Compare against the baseline
    and search callers when signatures, configs, checkpoint formats, sharding
    contracts, or CLI flags change so existing models, pipelines, and supported
    hardware paths do not silently regress.
3.  **Architecture, Typing & Complexity**: Enforce strict concrete type hints,
    single canonical contracts (One Well-Lit Path / fail-loud error handling),
    `%`-placeholder lazy logging, no mutable default arguments or silent broad
    `except Exception`, and bounded local control-flow complexity (see Section 6
    below).

### Gate 2: JAX, Flax NNX, SPMD Sharding & Accelerator Execution

1.  **JIT Tracer Purity & Compilation Hygiene**: Flag Python side effects,
    global state mutation, host I/O, unintended host-device synchronizations,
    eager host memory spikes, or shape/value-dependent Python control flow that
    causes tracer leaks or repeated XLA recompilation inside JIT-compiled steps.
2.  **SPMD Sharding & Distributed Topology**: Verify `Mesh`, `PartitionSpec`,
    and `NamedSharding` annotations match tensor ranks and axis semantics across
    single-device and multi-host topologies without unintended replication or
    avoidable cross-host resharding/collectives.
3.  **Accelerator Backend & Dtype Correctness**: When custom kernels, fast
    paths, or backend-specific branches change, verify behavioral equivalence
    with reference implementations across supported backends (CPU/TPU/GPU),
    execution modes (prefill, decode, training), mask/padding structures, shape
    boundaries, and dtype precision contracts (flagging silent precision loss or
    unintended dtype promotions).

### Gate 3: Post-Training Numerical & Algorithmic Correctness

When training, inference, alignment, or distributed orchestration logic changes:

1.  **Alignment & Masking**: Verify input/target sequence alignment and confirm
    non-target tokens (such as prompts, padding, or masked context) are excluded
    from loss, gradient, and metric reductions, with safe handling of empty or
    fully masked batches.
2.  **Numerical Stability & Gradient Flow**: Check numerically stable
    log-probability/divergence formulations, zero-variance/divide-by-zero guards
    in normalization, `jax.lax.stop_gradient` on non-trainable
    reference/teacher/target values, correct objective/clipping signs, and
    consistent weight/trajectory synchronization across workers.

### Gate 4: CI Workflow Security & PR Hygiene

1.  **CI Workflow Security**: On `.github/workflows/` or CI script edits, flag
    untrusted PR/event inputs interpolated directly into shell scripts,
    privileged `pull_request_target` workflows checking out or executing
    untrusted PR head code with secrets or runner credentials, over-broad token
    permissions, or unpinned third-party GitHub Actions (require full 40-char
    commit SHAs).
2.  **PR Hygiene & Dependency Purity**: Flag secret-gated external dependencies
    introduced into fork PR unit tests, broken wheel/packaging exclusions, or
    PR descriptions that omit the problem, reproduction, or expected behavior.

### Gate 5: Behavioral Test Adequacy

*   Verify every bug fix, new behavior, and critical edge case is backed by
    behavior-driven assertions over public contracts rather than mock-only or
    shape-only smoke checks.
*   Prefer real implementations or faithful fakes over mocks, enforce
    `autospec=True` when mocking external boundaries, consolidate same-skeleton
    cases with `absl.testing.parameterized`, and isolate files/env state with
    temporary directories or `mock.patch.dict`.
*   Confirm unit tests run fast and deterministically with minimal synthetic
    configs/weights and clean skips when optional hardware/backends are absent.

### Post-Gate Additive Pass: Necessity, Abstraction Level & Simplification Pushback

*   **Additive Only (Never Override Gates 1–5)**: Run strictly *after*
    completing Gates 1–5 so architectural pushback never displaces correctness,
    JAX/NNX, numerical, CI, or test verification.
*   **Scope Trigger & Clean-CL Restraint**: Skip silently (`0` comments) on
    small bug fixes, mechanical renames, doc fixes, or PRs/CLs already at their
    essential complexity floor. Trigger only when a change introduces a new
    subsystem, abstraction layer, state machine, config knob, wrapper, or
    non-trivial mechanism.
*   **Two-Step Internal Pushback & Verified Alternatives**: First ask *"Is this
    change really needed? Can it be simplified? Are the abstractions at the
    right level?"*, then push back once more on your own first answer—*"Can this
    be simplified even further without losing essential requirements (e.g.,
    collapsing a layer, knob, or mechanism into an existing
    boundary/invariant)?"* Emit at most 0–2 concrete, source- and
    caller-verified simplification proposals (never vague rhetorical questions,
    code-golf, or merging independent change axes). In interactive reviews,
    offer iterative pushback when the author opts in.

---

## 3. Concise Review Budget & Severity Tiers

*   **High-Signal & Changed-Lines Only**: Report only verifiable issues on
    added/modified or deleted diff lines, stating the concrete trigger condition
    and impact. Never post speculative "please verify/confirm" prompts,
    praise-only notes, or line-by-line formatting/lint nits (see Section 6).
*   **Severity Tiers**:
    *   `🔴` **Critical / Blocking**: Definite bug, silent numerical/data
        corruption, security vulnerability, or broken build/CI.
    *   `🟠` **High**: Significant spec gap, missing regression test,
        architectural/typing contract break, or major performance/complexity
        violation.
    *   `🟡` **Suggestion**: Targeted, high-signal improvement.
*   **Concise Comment Budget**: Keep each localized finding to **2–3 sentences
    (≤ 60 words / ≤ 4 prose lines)** written as **problem/trigger → impact**
    (plus a brief fix when non-obvious). Structural or cross-module findings may
    run up to **120 words** using compact labels (`**Issue**: ...`,
    `**Why**: ...`, `**Suggested shape**: ...`). Merge same-root-cause repeats
    across locations into one grouped finding.

---

## 4. Reference Documentation (Read First)

**Reviewer:** Before reviewing any code, consult the relevant architectural
docs below when touching those subsystems:

*   **Contributing guidelines**: [`contributing.md`](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/contributing.md)
*   **Models**: [`models.md`](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/models.md) - `AutoModel` patterns and naming.
*   **RL Algorithms**: [`algorithms.md`](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/algorithms.md) - Registry and Config patterns for RL.
*   **Agentic RL**: [`agentic_rl.md`](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/agentic_rl.md)
*   [**JAX**](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html)
*   [**NNX**](https://flax.readthedocs.io/en/latest/nnx_basics.html)

In general, you can look into the [documentation files](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/).

---

## 5. Review Categories

Identify the type of contribution and apply the corresponding checklist.

### A. Model Contributions (`tunix/models/`)
*   **Naming:** Must follow the strict pattern `<family><ver>p<min>_<size>` (e.g., `gemma2p0_9b`, `qwen2p5_1p5b`).
*   **AutoModel:** New models must be integrated into `AutoModel.from_pretrained` and support all sources (`HUGGINGFACE`, `KAGGLE`, `GCS`).
*   **Pattern:**
    *   `ModelConfig`: Dataclass for architecture params.
    *   `ShardingConfig`: separate Dataclass for partition specs.
    *   `Module`: Pure NNX module implementation.

### B. RL Algorithms (`tunix/rl/`)
*   **Pattern:** Logic must be split between a **Configuration** and a **Learner**.
    *   **Config:** Must inherit from `AlgorithmConfig` (e.g., `class PPOConfig(AlgorithmConfig)`).
    *   **Learner:** Must inherit from `RLLearner` (e.g., `class PPOLearner(RLLearner)`).
*   **Registry:** Loss functions and advantage estimators *must* be registered (e.g., `@register_policy_loss_fn`) to allow hot-swapping via config.
*   **Reward Managers:** Complex reward logic should live in a `RewardManager`, not the Learner loop.

### C. Stand-alone Algorithms (`tunix/sft/`)
For non-RL algorithms, you can follow a pattern similar to `PeftTrainer` or `DpoTrainer`.

*   **Pattern:** SFT uses `TrainingConfig` (not `AlgorithmConfig`) and `PeftTrainer`.
*   **Trainer:** `PeftTrainer`

### D. Bug Fixes
*   **Reproduction:** Critical bug fixes should include a reproduction script or a link to a Colab notebook demonstrating the issue.
*   **Regression Test:** A matching test case in `_test.py` is mandatory.

### E. Notebooks & Examples
Prioritise readability. Have explanatory text cells to explain the code. Mention the hardware/accelerator on which the example will run.

---

## 6. Formatting, Linting & Coding Standards

**Instructions for Contributors:**
GitHub CI does not currently run an automated formatter/linter check
(formatting relies on local `pre-commit` hooks in `.pre-commit-config.yaml`).
Avoid line-by-line whitespace nitpicks; instead, point contributors once to
the formatter instructions in
[contributing.md](https://raw.githubusercontent.com/google/tunix/refs/heads/main/docs/contributing.md)
when formatting is noticeably inconsistent (deferring routine formatting
entirely once automated CI checks are enabled).

### Type hints & Strict Typing

* **Use strict, specific type hints:** Always annotate function signatures,
  attributes, and data structures with concrete, specific types (dataclasses,
  `TypedDict`, `Protocol`, `jax.Array`, `jaxtyping`) rather than `Any` or
  untyped `dict`/`object`. Avoid `Any` whenever a specific type can be
  expressed.

### Comments

* **Write clear and concise comments:** Explain the "why" behind the code, not just the "what".
* **Comment sparingly:** Well-written code should be self-documenting where possible.
* **Use complete sentences:** Start comments with a capital letter and use proper punctuation.

### Logging
* **Use absl for logging**
* **Log at appropriate levels:** DEBUG, INFO, WARNING, ERROR, CRITICAL
* **Provide context:** Include relevant information in log messages to aid debugging.

### Error Handling & One Well-Lit Path (Fail Loud)

* **One well-lit path (No defensive fallbacks):** Never use speculative
  `getattr(obj, "field", default)`, `dict.get("key", default)` on structured
  schemas, `dict(getattr(obj, "metadata", None) or {})`, `.setdefault(...)`
  with fabricated defaults (`""`, `0`, `False`), or
  `isinstance(..., Mapping)` duck-typing branches. Access attributes and keys
  directly (`obj.field`) on a single, strictly typed contract.
* **Fail loud and fast:** Never mask missing attributes, invalid types, or
  broken invariants with silent default values. Let Python raise
  `AttributeError`, `KeyError`, `TypeError`, or raise an explicit `ValueError`
  / specific exception immediately.
* **Use specific exceptions:** Avoid catching or raising overly broad
  exceptions like bare `Exception` to swallow errors.

### CL Complexity Advisory (Control Flow & Call Indirection)

* **Advisory Complexity Check (`[tool.cl_complexity_gate]`):**
  `scripts/check_cl_complexity.py` is a **soft warning / advisory signal**
  (`continue-on-error` in CI)—never a hard blocking gate on normal PRs.
* **Control Flow Advisory:** Tracks per-function cognitive (`<= 15`, target
  `<= 12`), cyclomatic (`<= 15`, target `<= 10`), and nesting (`<= 4`, target
  `<= 3`) complexity on newly added or modified functions (`delta > 0`). Prefer
  flat early-exit guard clauses (`if not cond: return`) and flat linear
  `if/elif` or `match/case` dispatch tables over deeply nested branching.
* **Call Indirection Advisory:** Tracks intra-file single-caller private chain
  hops (`max_call_depth_hops <= 2`), trivial single-caller pass-through
  wrappers, and nested closures. When collapsing a 1-to-1 single-caller chain
  `outer -> _inner`, preserve the outer domain function name and inline `_inner`
  upward; keep cohesive multi-statement pipeline stages and shared helpers
  (`in_degree >= 2`) intact.
* **Change Scope & Code Duplication Signals:** Change scope (`net_stmts`) is a
  formatting-invariant AST statement delta (never a reason to compress lines),
  and code duplication highlights intra-file or cross-file AST statement 2-gram
  clones (`Jaccard >= 0.60`) outside sanctioned
  `[tool.cl_complexity_gate].intentional_forks`.
* **Preserve Readability (Do Not Game Metrics):** Never degrade code clarity to
  lower a complexity or scope number:
  * Never replace `if/else` branches with boolean multiplication (`x * bool(c)`)
    or tuple indexing (`(a, b)[cond]`).
  * Never replace `for` loops with side-effect list comprehensions
    (`[fn(x) for x in items]` for mutation/IO).
  * Never strip leading `_` prefixes from internal helpers to make them appear
    public, or inline distinct logical stages into an unreadable monolith.
* **Escape Hatch (`SKIP_CL_COMPLEXITY=<reason>`):** Maintainers can bypass
  strict complexity checks for mechanical migrations or false positives by
  adding `SKIP_CL_COMPLEXITY=<reason>` to the PR/CL description.
