<!-- DO NOT REMOVE! Placeholder for TOC. -->

# Distillation

Distillation trains a smaller **student** model to behave like a larger
**teacher**. Tunix supports two forms:

*   **[Knowledge distillation](#knowledge-distillation)** trains the student on
    a fixed dataset to match the teacher's outputs or internal activations.
*   **[On-policy distillation](#on-policy-distillation)** (OPD) trains the
    student on completions it sampled itself, using the teacher's
    log-probabilities of those samples as the learning signal.

Aspect        | Knowledge distillation      | On-policy distillation
------------- | --------------------------- | ----------------------------
Training data | A fixed dataset             | The student's own rollouts
Teacher       | Runs in the trainer         | Runs in a separate server
Signal        | Logits, features, attention | Log-probs of sampled tokens
Entry point   | `DistillationTrainer`       | `opd_config`, distributed RL

## Knowledge Distillation

`DistillationTrainer` (`tunix.distillation`) takes a student model, a teacher
model, and a strategy that defines the distillation loss:

*   **Logit distillation**: `LogitStrategy`
*   **Feature distillation**: `FeatureProjectionStrategy`,
    `FeaturePoolingStrategy`
*   **Attention distillation**: `AttentionTransferStrategy`,
    `AttentionProjectionStrategy`

See the
[API reference](https://tunix.readthedocs.io/en/latest/api/api_distillation.html)
and the
[logit distillation notebook](https://github.com/google/tunix/blob/main/tunix/examples/distillation/logit_distillation.ipynb).

## On-Policy Distillation

In on-policy distillation the student generates completions, a frozen teacher
scores them, and the student is updated toward the teacher on exactly the tokens
it sampled. The student is therefore corrected on its own outputs, not only on
text written by the teacher or taken from a dataset.

OPD runs in distributed RL training and reuses its rollout workers, GRPO loss,
trainer, and weight sync. It can be the only training signal or be combined with
a task reward.

### How It Works

1.  Rollout workers sample `num_generations` completions per prompt from the
    current student and record the log-probability of every sampled token.
2.  The orchestrator sends the prompt and completion token IDs of each
    trajectory to the teacher server, which returns the teacher's
    log-probability of the same tokens. The token IDs are scored as they are,
    without re-tokenization, and the IDs the server echoes are checked against
    the ones sent.
3.  Every sampled token gets the advantage

    ```
    advantage = task_reward_coefficient * A_grpo
                - coefficient * (logp_student - logp_teacher)
    ```

    where `A_grpo` is the group-normalized GRPO task advantage. A token that the
    teacher finds more likely than the student does is reinforced, and a token
    it finds less likely is discouraged. In expectation over the student's
    samples, `logp_student - logp_teacher` is the reverse KL divergence
    `KL(student || teacher)` at that token position.
4.  The trainer applies the GRPO policy loss with these advantages, and the
    updated weights are synced to the rollout workers before the next batch.

### Pure and Hybrid Objectives

*   **Pure OPD** (`task_reward_coefficient: 0.0`, the default): only the teacher
    signal trains the student. Task rewards are still computed and logged.
*   **Hybrid OPD + GRPO** (`task_reward_coefficient` above 0): the scaled GRPO
    task advantage is added to the teacher signal.

Setting `coefficient: 0.0` removes the teacher signal: the run trains on the
scaled task advantage alone and contacts no teacher.

### Requirements

A run has to meet the requirements below. Those on the configuration are
validated before the run starts, and every one that is not met is reported:

*   **Rollout**: `rollout_engine: inprocess_vllm` with unfiltered sampling
    (`temperature: 1.0`, `top_p: 1.0`, `top_k: -1` in `rollout_config`) and
    rollout log-probabilities (`agentic_grpo_config.use_rollout_logps: true`),
    so the recorded log-probabilities describe the distribution the student
    sampled from. With OPD enabled, rollouts also ignore the sampling defaults
    in the checkpoint's `generation_config.json`, and
    `vllm_config.engine_kwargs` must not override that.
*   **Loss**: the GRPO policy loss (`loss_algo: grpo`) without Score Centering
    (`score_centering: false`), both in `agentic_grpo_config`.
*   **On-policy updates**: `off_policy_steps: 0` and `num_iterations: 1` in
    `agentic_grpo_config`, `rl_training_config.mini_batch_size` equal to
    `batch_size`, and `weight_sync_config.in_flight_weight_updates: false`, so
    every optimizer step uses rollouts from the current student.
*   **With a teacher** (`coefficient` above 0): Raiden weight sync
    (`weight_sync_config.mode: raiden`),
    `agentic_grpo_config.drop_zero_variance_groups: false`,
    `opd_config.teacher_urls`, and `opd_config.teacher_tokenizer_path`.
*   **Tokenizers**: the student and teacher tokenizers must assign the same
    token IDs. The orchestrator compares the two vocabularies at startup.
*   **Length budgets**: prompts should fit `rollout_config.max_prompt_length`;
    filter longer ones out of the dataset. With padded batches (the default,
    without `rl_training_config.max_seq_tokens_per_device`), a trajectory whose
    prompt is longer than that, or whose response is longer than
    `rollout_config.total_generation_steps`, is skipped: the teacher does not
    score it and it does not train. With sequence packing no trajectory is
    skipped, and one longer than `max_seq_tokens_per_device` tokens fails the
    run.

### Configuration

OPD is configured in the `opd_config` section of the distributed RL
configuration.
[`base_dist_config.yaml`](https://github.com/google/tunix/blob/main/tunix/deployment/launch/base_dist_config.yaml)
holds the defaults:

*   `enabled` (`false`): turns OPD on. Evaluation runs (`run_mode=eval`) always
    run with OPD off and contact no teacher.
*   `coefficient` (`1.0`): weight of the teacher signal.
*   `task_reward_coefficient` (`0.0`): scale on the normalized GRPO task
    advantage.
*   `teacher_engine` (`"vllm"`): engine that serves the teacher. `vllm`, which
    uses vLLM's OpenAI-compatible `/v1/completions` endpoint, is the only engine
    today.
*   `teacher_urls` (`{}`): mapping from teacher name (`[A-Za-z0-9_-]+`) to
    HTTP(S) base URL (or `/v1` / `/v1/completions` URL), without credentials,
    query string, or fragment. `"default"` scores records without
    `metadata["opd_teacher"]` (see [Multiple Teachers](#multiple-teachers)).
*   `teacher_tokenizer_path` (`""`): tokenizer of the checkpoint the teacher
    serves, as a local path or a Hugging Face id.
*   `timeout_seconds` (`60.0`): socket timeout of a scoring request.
*   `max_concurrency` (`8`): number of scoring requests in flight at once, per
    teacher.

The `opd` example sets:

```yaml
opd_config:
  enabled: true
  coefficient: 1.0
  task_reward_coefficient: 0.0
  teacher_engine: "vllm"
  teacher_tokenizer_path: "Qwen/Qwen3-8B"
  timeout_seconds: 120.0
  max_concurrency: 8
```

and takes `opd_config.teacher_urls.default` on the command line.

### Teacher Server

The teacher runs in its own server, separate from the training run. The
orchestrator loads only the teacher's tokenizer. With `teacher_engine: "vllm"`,
serve the teacher with vLLM, for example on 4 TPU chips:

```bash
vllm serve Qwen/Qwen3-8B \
  --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 8192 \
  --host 0.0.0.0 --port 8000
```

*   Keep vLLM's default `--logprobs-mode raw_logprobs`.
*   `--max-model-len` must cover the longest prompt plus completion: an
    over-length scoring request fails the run.
*   A scoring request that times out, loses its connection, or gets HTTP 429 or
    5xx is retried with backoff a few times. Any other error, or a response
    whose tokens do not match the request, fails the run at once.

A different serving engine needs a `TeacherCodec` (endpoint path, request
encoding, and response decoding) registered in
[`teacher_engines.py`](https://github.com/google/tunix/blob/main/tunix/rl/distillation/teacher_engines.py).

### Multiple Teachers

To distill from multiple teachers, map names (`[A-Za-z0-9_-]+`) to URLs in
`opd_config.teacher_urls` and tag records with `metadata["opd_teacher"]`:

```yaml
opd_config:
  enabled: true
  teacher_tokenizer_path: "Qwen/Qwen3-8B"
  teacher_urls:
    default: "http://general-teacher:8000"  # optional fallback for untagged records
    math: "http://math-teacher:8000"
    code: "http://code-teacher:8000"
```

```python
{"prompt": question, "metadata": {"answer": answer, "opd_teacher": "math"}}
```

A record that names a teacher that is not configured fails the run, and so does
an untagged record when no `default` is configured. All teachers share
`teacher_engine`, `teacher_tokenizer_path` (loaded once), `timeout_seconds`, and
per-teacher `max_concurrency`.

Every in-flight scoring request holds a thread of the orchestrator's default
thread pool (`min(32, CPU count + 4)` threads in Python), which the program's
other background work also uses. Keep `max_concurrency` times the number of
teachers below that size.

### Running the Example

The
[`opd` example](https://github.com/google/tunix/tree/main/tunix/examples/rl/opd)
distills Qwen3-8B into Qwen3-0.6B on GSM8K with pure OPD, on one 8-chip TPU
host. With the teacher serving at `teacher-host:8000`:

```bash
bash tunix/examples/rl/opd/launcher.sh \
  opd_config.teacher_urls.default=http://teacher-host:8000
```

Set `opd_config.task_reward_coefficient` above 0 for a hybrid OPD + GRPO run, or
add `--dry-run` to print the node commands without starting them. The example's
README also covers GKE, where `k8s_teacher.yaml` deploys the teacher and
`k8s_launcher.sh` starts the run.

### Metrics

Each training step logs these metrics:

*   `opd/train/reverse_kl`: mean of `logp_student - logp_teacher` over the
    tokens the teacher scored.
*   `opd/train/teacher_logprob` and `opd/train/student_logprob`: mean teacher
    and student log-probabilities of those tokens.
*   `opd/train/token_count`: number of scored tokens.
*   `opd/train/skipped_trajectories`: number of trajectories skipped for
    exceeding a length budget (see [Requirements](#requirements)).

A falling `reverse_kl` means the student is moving toward the teacher on its own
samples.

### Troubleshooting

*   **`opd/train/reverse_kl` starts near zero.** The teacher and the student
    give the student's samples almost the same probabilities, for example when
    the teacher serves the student's own checkpoint. `coefficient` scales the
    teacher signal but cannot create one: use a teacher that differs from the
    student.
*   **`reverse_kl` falls but the task reward does not improve.** OPD moves the
    student toward the teacher, whether or not the teacher is better at the
    task. A teacher that adds little leaves the reward flat, and a weaker one
    lowers it. The larger released Qwen3 models, for example, were themselves
    distilled from larger Qwen3 models and barely move under OPD, which is why
    the example distills Qwen3-8B into Qwen3-0.6B.
*   **`opd/train/skipped_trajectories` is high.** Many trajectories exceed a
    length budget (see [Requirements](#requirements)). If the student rarely
    stops and its responses run to the budget, check the prompt format: the
    example applies the model's chat template with `chat_parser_config`.
    Otherwise raise `rollout_config.total_generation_steps` or filter long
    prompts out of the dataset.
*   **The run fails with `Teacher scoring failed with HTTP status 400` and a
    context-length message.** A prompt plus its completion is longer than the
    teacher server accepts. Raise `--max-model-len` to at least
    `max_prompt_length` plus `total_generation_steps`.
*   **The run fails with a teacher timeout or connection error.** The request
    was retried and still failed. Check that the teacher is serving before the
    run starts, then raise `opd_config.timeout_seconds`, lower
    `opd_config.max_concurrency`, or give the teacher more capacity.
*   **Startup fails with `Student and teacher tokenizers differ`.** The two
    tokenizers assign different token IDs. OPD needs a teacher that shares the
    student's vocabulary.
*   **Startup fails with `opd_config.enabled requires ...`.** The message lists
    every requirement the configuration does not meet (see
    [Requirements](#requirements)).

### References

*   [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
    (Thinking Machines, 2025): sampled-token OPD as a per-token advantage of the
    negative reverse KL, the form implemented here.
*   [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543):
    reverse-KL distillation on the student's own samples, optimized with policy
    gradients.
*   [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
    (GKD): training on student-generated sequences with teacher feedback.
*   [Rethinking On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2604.13016):
    when OPD succeeds or fails, and sampled-token versus top-k supervision.
