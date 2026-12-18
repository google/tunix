<!-- DO NOT REMOVE! Placeholder for TOC. -->

# Metrics

Tunix provides a comprehensive observability stack for training LLMs,
encompassing everything from basic training metrics to detailed execution
traces. This section is composed of four main pillars:

*   **[Collected Metrics](#collected-metrics)**: Describes a rich
    set of system, model, and RL-specific performance metrics out of the box.
*   **[Metric Loggers](#metric-loggers)**: Describes a flexible,
    protocol-based logging system that allows you to seamlessly integrate with
    your preferred logging service (e.g., TensorBoard, Wandb, CLU) or create
    custom backends.
*   **[Performance Metric Tracing](#performance-metric-tracing)**: Describes a
    built-in, lightweight tracing system that generates detailed execution
    timelines for deep performance analysis and visualization in Perfetto.
*   **[Distributed RL OpenTelemetry Event Logs and Perfetto Traces](#distributed-rl-opentelemetry-event-logs-and-perfetto-traces)**:
    Describes how to convert multi-node distributed RL OpenTelemetry event logs
    (SDK JSONL chunks, OTel Collector files, or Cloud Logging exports) into
    offline Perfetto traces for visual or programmatic analysis.

## Collected Metrics

Tunix automatically collects a rich set of metrics during training to help you
monitor performance, convergence, and resource utilization.

### Common Metrics (SFT & RL)

`MetricsLogger` records scalar events using the format
`<prefix>/<mode>/<metric_name>`, where `<mode>` is `train` or `eval` and
`<prefix>` defaults to `""` in standalone SFT (e.g., `/train/loss` unless
`TrainingConfig.metrics_prefix` is set) and `"actor"` / `"critic"` in RL
trainers (e.g., `actor/train/loss`):

*   **`<prefix>/<mode>/loss`**: The training or evaluation loss for the current
    step.
*   **`<prefix>/<mode>/perplexity`**: The perplexity of the model on the batch
    (`exp(loss)`).
*   **`<prefix>/<mode>/learning_rate`**: The current learning rate extracted
    from the optimizer state (logged when the optimizer is wrapped with
    `optax.inject_hyperparams`).
*   **`<prefix>/<mode>/grad_norm`**: The global gradient norm computed during
    `train_step` (`train` mode).

### DPO & ORPO-Specific Metrics

For Direct Preference Optimization (DPO) and Odds Ratio Preference Optimization
(ORPO) training, Tunix collects preference-specific alignment and loss metrics
under `<prefix>/<mode>/<metric_name>` (`<mode>` is `train` or `eval`):

*   **`rewards/<mode>/chosen`**: The average implicit reward for the chosen responses (calculated using policy and reference log probs for DPO, or using length-averaged policy log probs for ORPO).
*   **`rewards/<mode>/rejected`**: The average implicit reward for the rejected responses.
*   **`rewards/<mode>/margin`**: The difference between chosen and rejected rewards (`rewards/chosen - rewards/rejected`). A positive margin indicates the model prefers the chosen responses.
*   **`rewards/<mode>/accuracy`**: The frequency with which the chosen response has a higher reward than the rejected response (should approach 1.0 as training converges).
*   **`log_probs/<mode>/chosen`**: The average log probability of the chosen responses under the policy model.
*   **`log_probs/<mode>/rejected`**: The average log probability of the rejected responses under the policy model.
*   **`<prefix>/<mode>/odds_ratio`** *(ORPO only)*: The average odds ratio between the chosen and rejected responses.
*   **`<prefix>/<mode>/sft_loss`** *(ORPO only)*: The supervised fine-tuning loss component (NLL) of the ORPO loss.
*   **`<prefix>/<mode>/or_loss`** *(ORPO only)*: The odds ratio preference loss component of the ORPO loss.

### RL-Specific Metrics (PPO/GRPO)

For Reinforcement Learning jobs, `RLEngine` logs buffered scalar metrics using
the first `/` segment as the category prefix and inserting `<mode>` (`train` or
`eval`): `<category>/<mode>/<name>` (metrics without a `/` use
`global/<mode>/<name>`).

#### Rewards & Scores

*   **`rewards/<mode>/mean`**, **`rewards/<mode>/std`**,
    **`rewards/<mode>/max`**, **`rewards/<mode>/min`**,
    **`rewards/<mode>/sum`**: Statistics of the per-trajectory total reward over
    the step's scored trajectories (`rewards/<mode>/sum` is the step total; PPO
    also logs KL-adjusted sequence totals under
    `rewards/<mode>/reward/{mean,max,min}`). Trajectories whose total reward is
    not finite (for example a `NaN` environment reward) are excluded from
    training and from these statistics. When `drop_zero_variance_groups=True`,
    `rewards/<mode>/{mean,std,max,min,sum}` (along with
    `RLStepResult.reward_mean` and the step log line) stay kept-only (trained
    batch), while `rewards/<mode>/unfiltered_mean` reports the **unfiltered**
    mean across all valid finite rewards from both kept groups and dropped
    tied-reward groups and `rollout/<mode>/tied_rewards_dropped_mean` reports
    the dropped tied-group mean (when at least one dropped trajectory has a
    valid finite reward).
*   **`rewards/<mode>/nonfinite_frac`**: Fraction of scored trajectories
    excluded because their total reward is not finite (kept groups only when
    `drop_zero_variance_groups=True`; non-finite rewards in dropped tied groups
    are still excluded from `rewards/<mode>/unfiltered_mean` and
    `rollout/<mode>/tied_rewards_dropped_mean`).
*   **`rewards/<mode>/score/mean`**, **`rewards/<mode>/score/max`**,
    **`rewards/<mode>/score/min`**: Statistics of the raw scores from the reward
    model or reward functions (before algorithm-specific modifications like KL
    penalty).
*   **`rewards/<mode>/reward_kl_penalty`**: The KL divergence penalty applied to
    the reward (if applicable in PPO).
*   **`rewards/<mode>/<reward_fn_name>`**: If using multiple reward functions,
    individual reward components are logged by name (mean over trajectories
    with a finite total, skipping `NaN` scores). Reward functions may not be
    named after the summary metrics above.
*   **`rewards/<mode>/env`**: When `reward_mode="env"` is combined with
    additional `reward_fns`, the environment trajectory reward component is
    logged alongside each `rewards/<mode>/<reward_fn_name>` (omitted when
    `reward_fns` is empty so pure environment rewards are not duplicated under
    `rewards/*`).

#### Policy & Value (GRPO & PPO)

*   **`advantages/<mode>/mean`**, **`advantages/<mode>/max`**,
    **`advantages/<mode>/min`**: Statistics of the advantages.
*   **`advantages/<mode>/returns/mean`**, **`advantages/<mode>/returns/max`**,
    **`advantages/<mode>/returns/min`** *(PPO)*: Statistics of the GAE returns.
*   **`advantages/<mode>/old_values/mean`**,
    **`advantages/<mode>/old_values/max`**,
    **`advantages/<mode>/old_values/min`** *(PPO)*: Statistics of the value
    function estimates from rollout/inference.
*   **`actor/<mode>/kl`** *(GRPO)*: Mean KL divergence between the actor and
    reference policies.
*   **`actor/<mode>/pg_clipfrac`**: The fraction of the batch where the policy
    gradient ratio was clipped.
*   **`critic/<mode>/vf_clipfrac`** and **`critic/<mode>/vpred_mean`** *(PPO)*:
    Critic value clipping fraction and mean predicted value.
*   **`loss/<mode>/entropy`** *(PPO)*: The entropy of the policy (when
    `entropy_coef > 0`).

#### Rollout Correction & Off-Policy Diagnostics (`rollout_corr/`) *(GRPO)*

All sampler-vs-trainer mismatch and off-policy correction metrics are grouped
under a single top-level `rollout_corr/<mode>/...` dashboard panel:

*   **`rollout_corr/<mode>/{logp_diff_mean,logp_diff_max,prob_diff_mean,prob_diff_max,mult_prob_error_mean,mult_prob_error_max,probs_pearson_corr}`**:
    Token-level numerical agreement between rollout and trainer
    log-probabilities and probabilities: absolute differences
    `|trainer_logp - rollout_logp|` (`logp_diff_*`) and
    `|exp(trainer_logp) - exp(rollout_logp)|` (`prob_diff_*`), multiplicative
    error `mult_prob_error = exp(min(|trainer_logp - rollout_logp|, 20))`, and
    exact parallel Pearson correlation via Chan's formula (logged when rollout
    log-probabilities are available, i.e. `use_rollout_logps=True`).
*   **`rollout_corr/<mode>/{seq_kl_mean,seq_geo_ratio_mean,seq_geo_ratio_max}`**:
    Sequence-level distribution shift diagnostics (`seq_kl_mean` =
    `mean_seq(mean_tok(rollout_logp - trainer_logp))`, `seq_geo_ratio` =
    `exp(mean_tok(trainer_logp - rollout_logp))`; logged when rollout
    log-probabilities are available, i.e. `use_rollout_logps=True`).
*   **`rollout_corr/<mode>/{is_weight_mean,is_weight_min,is_weight_max,is_clipped_frac}`**:
    Per-token importance-sampling weight statistics and truncation rate at
    `sampler_is_threshold`. `is_weight_mean` and `is_weight_min` are always
    logged in `grpo_loss_fn` (1.0 when no IS/RS weights are applied);
    `is_weight_max` and `is_clipped_frac` are logged when `sampler_is="token"`
    (with `is_weight_max` also logged when `sampler_rs` is enabled).
*   **`rollout_corr/<mode>/{rs_rejected_frac,seq_error_masked_frac,seq_error_masked_count}`**:
    Conditional fraction/count of tokens or sequences rejected by rejection
    sampling (logged when `sampler_rs` is set) or masked by sequence-level
    divergence filtering (logged when `seq_logprob_error_threshold` is set).
*   **`rollout_corr/<mode>/score_centering/{head_mass_q_mean,tail_ratio_rho_mean,abs_coeff_sum_mean}`**:
    Score Centering diagnostics (logged when `score_centering=True`).

#### Generation & Data

*   **`completions/<mode>/mean_length`**, **`completions/<mode>/max_length`**,
    **`completions/<mode>/min_length`** *(GRPO)*: Statistics on the token length
    of generated completions.
*   **`generation/<mode>/completions/mean_length`**,
    **`generation/<mode>/completions/max_length`**,
    **`generation/<mode>/completions/min_length`** *(PPO & Agentic GRPO)*:
    Statistics on the token length of generated completions.
*   **`global/<mode>/actor_dequeue_time`**: Time spent waiting to dequeue
    rollout batches when asynchronous rollout is enabled.

> **Note:** String fields buffered during reward evaluation (such as `prompts`,
> `completions`, and `trajectory_ids`) are intentionally skipped by scalar
> `MetricsLogger` backends (`RLEngine._log_metrics`). To persist full text
> prompts, responses, and rewards per episode, configure `log_dir` to use
> `AsyncTrajectoryLogger`.

## Metric Loggers

Tunix provides a flexible, protocol-based logging system that allows you to
integrate any logging service or library.

The primary interface for logging is the `MetricsLogger`. It is configured
using `MetricsLoggerOptions`. Below is an example of how to configure the
`MetricsLogger`. **Note**: The exact fields that need to be configured depend
on the backend, which typically defaults based on the execution environment. See
[Logging Backends Supported](#logging-backends-supported) for details on
backend-specific configurations.

```python
from tunix.sft import metrics_logger

options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/logs",
    project_name="my-project",
    run_name="experiment-1",
)
logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
```

With the above, agentic_grpo_learner will by default start an async trajectory
logger which logs the trajectories including prompts, responses, etc. to the
specified `log_dir`.

### Enabling Metrics in Jobs

Once you have your `MetricsLoggerOptions` configured, you can pass it to your
SFT or RL job via the training configuration.

#### Supervised Fine-Tuning (SFT)

For SFT, pass the `metrics_logging_options` to the `TrainingConfig`.

```python
from tunix.sft import metrics_logger
from tunix.sft import peft_trainer

options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/logs",
    project_name="my-sft-project",
)

training_config = peft_trainer.TrainingConfig(
    eval_every_n_steps=100,
    metrics_logging_options=options,
    # ... other configurations
)

trainer = peft_trainer.PeftTrainer(
    model=model,
    optimizer=optimizer,
    training_config=training_config,
)
```

#### Reinforcement Learning (RL)

For RL, pass the `metrics_logging_options` to the `RLTrainingConfig`, which is
then used in `ClusterConfig`.

```python
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.sft import metrics_logger

options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/logs",
    project_name="my-rl-project",
)

training_config = rl_engine_lib.RLTrainingConfig(
    actor_optimizer=optimizer,
    metrics_logging_options=options,
    # ... other configurations
)

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh=role_to_mesh,
    training_config=training_config,
    rollout_config=rollout_config,
    # ... other configurations
)

engine = rl_engine_lib.RLEngine(
    actor=actor_model,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
)
```

### Logging Backends Supported

Tunix supports several logging backends out of the box, powered by `metrax`
[link](https://github.com/google/metrax/). The default backend selection
depends on the execution environment.

#### Wandb

[Weights & Biases](https://wandb.ai/) is a supported backend for experiment tracking. ([Backend Code](https://github.com/google/metrax/blob/main/src/metrax/logging/wandb_backend.py))

*   **Availability**: *Enabled by default* in external environments (if `wandb`
    is installed).
*   **Configuration**:
    *   `project_name`: Sets the Wandb project name (default: "tunix").
    *   `run_name`: Sets the specific run name. If not provided, it defaults to
        a timestamp (e.g., `2025-01-14_08-40-01`). **Note:** Wandb distinguishes
        between a run name and a run id. Runs with the same name are tracked as
        separate entities differentiated by their run id.

#### TensorBoard

[TensorBoard](https://www.tensorflow.org/tensorboard) is supported for visualizing metrics. ([Backend Code](https://github.com/google/metrax/blob/main/src/metrax/logging/tensorboard_backend.py))

*   **Availability**: *Enabled by default* in external environments.
*   **Configuration**:
    *   `log_dir`: Directory where event files are written.
    *   `flush_every_n_steps`: Frequency of flushing logs to disk (default: 100).

#### Google Cloud ML Diagnostics

[Google Cloud ML Diagnostics](https://github.com/AI-Hypercomputer/google-cloud-mldiagnostics)
(`tunix.rl.infra.metrics.mldiag_backend.MLDiagScalarBackend`) streams RL training and
evaluation scalars to Google Cloud Logging alongside TensorBoard. See
[RL Monitoring and Profiling with Google Cloud ML Diagnostics](https://github.com/google/tunix/blob/main/docs/ml_diagnostics.md)
for setup and per-role profiling instructions.
### Custom metric logger

You can integrate any logging service by creating a custom backend that conforms
to the `metrax.logging.LoggingBackend` protocol.

#### 1. The Protocol

Your custom backend class only needs to implement `log_scalar` and `close`.
Explicit inheritance from a base class is not required since Metrax uses
Python's structural typing (duck typing).

```python
from typing import Protocol
import numpy as np

class LoggingBackend(Protocol):
  def log_scalar(self, event: str, value: float | np.ndarray, **kwargs):
    """Logs a scalar value.

    Args:
      event: The name of the metric/event (e.g., "train/loss").
      value: The scalar value of the metric.
      **kwargs: Additional arguments, typically including 'step' (int).
    """
    ...

  def close(self):
    """Closes the logger and flushes any pending data."""
    ...
```

#### 2. Creating a Custom Backend

Here is an example of a backend that simply prints metrics to stdout:

```python
class SimplePrintBackend:
    def log_scalar(self, event, value, **kwargs):
        print(f"Logged {event}: {value}")

    def close(self):
        print("Closing backend.")
```

#### 3. Using Your Custom Backend

To use your custom backend, pass a list of **factories** (callables that each
return a `LoggingBackend` instance) under
`backend_kwargs={"custom_backend": [...]}` in `MetricsLoggerOptions`. This
ensures configuration objects remain serializable and safe to copy.

> **Note:** Providing `backend_kwargs={"custom_backend": [...]}` overrides the
> default TensorBoard and Weights & Biases backends. Include
> `functools.partial(metrics_logger.TensorboardBackend, log_dir=...)` or
> `metrics_logger.WandbBackend` in the `"custom_backend"` list if you want to
> keep them active alongside your custom backend.

##### Case A: Simple Backend (No Arguments)

If your backend class requires no arguments in its `__init__`, you can simply
pass the class itself.

```python
options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/logs",
    backend_kwargs={"custom_backend": [SimplePrintBackend]},
)

logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
```

##### Case B: Backend with Arguments

If your backend requires arguments, use `functools.partial` or a `lambda` to
create a zero-argument factory.

```python
class FileBackend:
    def __init__(self, filename):
        self.file = open(filename, 'w')

    def log_scalar(self, event, value, **kwargs):
        self.file.write(f"{event},{value}\n")

    def close(self):
        self.file.close()

# Create a factory using a lambda
my_file_factory = lambda: FileBackend(filename="/tmp/metrics.csv")

options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/logs",
    backend_kwargs={"custom_backend": [my_file_factory]},
)

logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
```

## Performance Metric Tracing

Tunix provides a highly lightweight performance tracing and metrics collection
system designed specifically for RL workflows. Unlike detailed profiling tools
(e.g., xprof or standard JAX profiling), which collect exhaustive low-level
details but incur significant overhead and are typically only used for short
debugging intervals (e.g., 10s of seconds), this tracing system is designed
with minimal overhead. It can safely be left enabled for the entire duration
of your training run. It allows you to monitor the execution time of different
stages (e.g., rollout, actor training, reference inference) across both host
and device timelines.

> **Note:** In the CLI, performance metric tracing is supported across RL entry
> points (`grpo_main.py`, `grpo_vllm_main.py`, and `ppo_main.py`) via
> `rl_training_config.perf_metrics_options`.

There are currently two versions of the performance metrics system:

*   **Original Version (v1)** ([Code](https://github.com/google/tunix/blob/main/tunix/perf/export.py)):
    Uses `PerfSpanQuery` to extract spans and compute metrics (e.g., rollout
    time, wait time).
*   **Experimental Version (v2)** ([Code](https://github.com/google/tunix/blob/main/tunix/perf/experimental/export.py)):
    A more flexible version that tracks `Timeline` objects and is planned to
    replace v1.

Both versions can export metrics to your custom export function and write
detailed Perfetto trace files that can be visualized at
[ui.perfetto.dev](https://ui.perfetto.dev/).

### Using Performance Metrics via CLI

When running Tunix via the CLI, you can configure performance metrics by
providing a `perf_metrics_options` dictionary inside your `rl_training_config`.

```yaml
rl_training_config:
  perf_metrics_options:
    enable_perf_v1: true         # Enable v1 (default: true)
    enable_perf_v2: false        # Enable v2 (default: false)
    enable_trace_writer: true    # Enable writing Perfetto trace files (default: true)
    trace_dir: "/tmp/perf_trace" # Directory to write the trace files to
    custom_export_fn_path: "path.to.my.custom_fn"       # Optional path to a custom v1 export function
    custom_export_fn_path_v2: "path.to.my.custom_fn_v2" # Optional path to a custom v2 export function
```

The CLI automatically parses these options, initializes the appropriate export
functions, and registers them with the training cluster.

Note that `enable_perf_v1` and `enable_perf_v2` can be toggled independently,
allowing you to use one or both systems simultaneously. If you wish to use a
custom export function instead of the defaults, you must provide the fully
qualified import path to your function via `custom_export_fn_path` (for v1) and
`custom_export_fn_path_v2` (for v2).

### Using Performance Metrics via Code

If you are initializing the `RLEngine` programmatically, you must construct a
`PerfMetricsConfig` and pass it to the engine manually.

#### Original Version (v1)

In v1, use `PerfMetricsExport.from_cluster_config()` to generate a default
export function. This function automatically computes various duration metrics
based on the cluster's mesh topology (e.g., whether the rollout and actor models
are collocated or on different TPU meshes; see
[code](https://github.com/google/tunix/blob/main/tunix/perf/export.py#L127)).
The metrics are aggregated per `global_step` and use the
[Metric Logger](#metric-loggers) to log to the desired output. For example,
if TensorBoard is activated:

![Perf Metrics TensorBoard](images/perf_metrics_TB.png)

By default, v1 also writes detailed execution traces to Perfetto Proto formatted
file. It reads `perf_metrics_options` from the cluster configuration to
initialize the trace writer. You can specify the output directory by configuring
`trace_dir` within `PerfMetricsOptions` inside your `RLTrainingConfig`.

```python
from tunix.perf import metrics as perf_metrics
from tunix.perf import export as perf_export
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.sft import metrics_logger

# 1. Define metric logger and perf metrics options on RLTrainingConfig.
metric_logger_options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/tensorboard/grpo",
    project_name="my-rl-project",
)
perf_options = perf_metrics.PerfMetricsOptions(
    enable_perf_v1=True,
    enable_trace_writer=True,
    trace_dir="/tmp/perf_traces",
)

training_config = rl_engine_lib.RLTrainingConfig(
    actor_optimizer=optimizer,
    metrics_logging_options=metric_logger_options,
    perf_metrics_options=perf_options,
    # ... other configurations
)

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh=role_to_mesh,
    training_config=training_config,
    rollout_config=rollout_config,
)

# 2. Create a PerfMetricsConfig object.
perf_config = perf_metrics.PerfMetricsConfig()
perf_config.custom_export_fn = (
    perf_export.PerfMetricsExport.from_cluster_config(cluster_config)
)

# 3. Pass the config to the RLEngine.
engine = rl_engine_lib.RLEngine(
    actor=actor_model,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
    perf_config=perf_config,
)
```

#### Experimental Version (v2)

For the experimental version, you can use the default export function, which
writes the raw timelines to a Perfetto trace file by using the
`PerfMetricsExport` class. The trace files can be written to a directory
by defining `trace_dir`. If `trace_dir` is not provided, it defaults to
`/tmp/perf_traces`. The v2 version supports local files and remote endpoints
supported by `etils.epath` including GCS such as `gs://your-bucket/path/`.

Note that v2 is still experimental and additional
capabilities, such as exporting aggregated metrics to TensorBoard, are WIP. Once
the functionality is complete, v2 will be replacing the original version.

```python
from tunix import PerfMetricsConfig
from tunix.perf.experimental.export import PerfMetricsExport
from tunix.rl import rl_cluster as rl_engine_lib


# 1. Define cluster_config (as you would for your RL job)
cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh=role_to_mesh,
    training_config=training_config,
    rollout_config=rollout_config,
)

# 2. Create a PerfMetricsConfig with custom_export_fn_v2 defined.
perf_metrics_config = PerfMetricsConfig(
    custom_export_fn_v2=PerfMetricsExport.from_cluster_config(
        cluster_config=cluster_config,
        trace_dir="/tmp/agentic_perf",
    ).export_metrics
)

# 3. Pass the config to the RLEngine.
engine = rl_engine_lib.RLEngine(
    actor=actor_model,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
    perf_config=perf_metrics_config,
)
```

### Custom Export Functions

If you want to compute custom metrics from the collected spans instead of using
the defaults, you can define and provide your own export function.

**Custom Export Function for v1:**
A v1 export function takes a `PerfSpanQuery` and returns a dictionary of
metrics.

```python
from tunix.perf import metrics as perf_metrics

def my_custom_export_fn(query: perf_metrics.PerfSpanQuery) -> perf_metrics.MetricsT:
    # Example: query main thread for the latest 'global_step' group
    global_steps = query().main().last_group("global_step").get()
    if global_steps:
        # MetricsT maps metric names to (value, optional_aggregation_fn)
        return {"perf/custom_step_time": (global_steps[0].duration, None)}
    return {}

perf_config.custom_export_fn = my_custom_export_fn
```

**Custom Export Function for v2:**
A v2 export function takes a mapping of timeline IDs to their respective
`Timeline` objects.

```python
from tunix.perf import metrics as perf_metrics
from tunix.perf.experimental import tracer

def my_custom_export_fn_v2(timelines: dict[str, tracer.Timeline]) -> perf_metrics.MetricsT:
    # Example: iterate over committed steps across host and device timelines
    durations = []
    for tl_id, timeline in timelines.items():
        for step_spans in timeline.committed_steps:
            for span in step_spans.values():
                if span.name == "peft_train":
                    durations.append(span.end - span.begin)
    if durations:
        return {"perf/custom_peft_train_time": (durations[-1], None)}
    return {}

perf_config.custom_export_fn_v2 = my_custom_export_fn_v2
```

### Visualizing with Perfetto

If you have enabled the trace writer (by setting `enable_trace_writer: true` via
the CLI or by specifying `trace_dir` in your configuration), a proto-formatted
file (e.g., `perfetto_trace_1771973518.pb`) containing the raw spans and
timelines will be saved to the specified directory (which defaults to
`/tmp/perf_traces`). To view the trace, download the file to your local
machine and drag-and-drop it into the
[Perfetto UI](https://ui.perfetto.dev/). The interface allows you to
interactively zoom, pan, and query the execution trace, as shown below:

![Perf Metrics Perfetto](images/perf_metrics_perfetto.png)

## Distributed RL OpenTelemetry Event Logs and Perfetto Traces

For disaggregated distributed RL runs (`tunix.rl.infra`, `tunix.deployment`),
orchestrator, rollout, trainer, and weight-sync processes emit structured
OpenTelemetry event logs (`tunix.lineage.*`, `tunix.event.*`,
`tunix.step.commit`). Use the offline
converter `tunix.rl.common.lineage_perfetto` to turn one
run's event logs into Chrome Trace Event JSON for
[Perfetto UI](https://ui.perfetto.dev/) or programmatic analysis.

Slice names and categories are derived directly from each record's
`tunix.component` and `tunix.operation` fields with no hardcoded event-to-label
mapping:

*   **One track per `tracking_id` with DAG flow arrows**: Every entity keeps its
    own track (shared multi-parent entities such as packed microbatches render
    once under `shared` instead of duplicating onto each parent prompt track).
    Process groups are resolved generically by walking `parent_tracking_ids` to
    external roots, and Perfetto flow arrows (`ph="s"` -> `ph="f"`, `bp="e"`)
    connect every `parent_tracking_ids` edge and cross-track `tracking_id`
    reference (`batch_id`, `microbatch_ids`).
*   **Paired `*_start` / `*_done` events** become execution slices named
    `<operation>` with `cat=<component>` and merged start/done attributes
    (`duration_s`, `ok`, `auto_h2d`, etc.).
*   **Single-point milestones** outside paired intervals span to the next event
    until a terminal operation (`committed`, `filtered`, `dropped`, `invalid`),
    named `<component>.<operation>`. Every raw record is also kept as an instant
    marker (`ph="i"`).
*   **`tunix.step.commit` records** render on the top `train steps` track using
    `step_clock` (falling back to `step_time_sec`) with per-step metrics and ID
    lists in `args`.

### Step 1: Collect Event Logs (3 Supported Input Formats)

1.  **Direct SDK JSONL directory (`otel_config.export_dir`)**: Each process
    writes immutable `events_<role>_<worker_id>_*.jsonl` chunks via
    `ChunkedJsonlLogExporter`. Pass the local directory directly to `--input`
    (`metrics_*.jsonl` files are skipped automatically). If `export_dir` is a
    remote `gs://` URI, copy it locally first (for example
    `gcloud storage cp -r gs://<BUCKET>/<PREFIX>/otel /tmp/otel_export_dir`).
2.  **OTel Collector `file/events` JSONL**: Pass `/tmp/tunix-otel-events.jsonl`
    (local collector) or copy `/tmp/otelcol-storage/tunix-otel-events.jsonl`
    from the GKE collector pod (`kubectl cp`).
3.  **Cloud Logging JSON export**:

    ```bash
    gcloud logging read \
      'logName="projects/<PROJECT>/logs/tunix-rl-events" AND labels."tunix.run_id"="<RUN_ID>"' \
      --project=<PROJECT> --order=asc --freshness=7d --limit=100000 \
      --format=json > /tmp/events.json
    ```

    Pass `--order=asc` so chronological and equal-timestamp order is preserved
    instead of Cloud Logging's default newest-first truncation, and adjust
    `--freshness` (or add a `timestamp>="..."` filter) and `--limit` to cover
    older or larger runs.

### Step 2: Convert Event Logs to Perfetto Trace JSON

```bash
python -m tunix.rl.common.lineage_perfetto \
    --input=/tmp/otel_export_dir \
    --run_id=<RUN_ID> \
    --output=/tmp/lineage_trace.json
```

`--run_id` may be omitted when the input contains only one run.

### Step 3: Inspect or Programmatically Analyze the Trace

*   **Interactive visualization**: Open `/tmp/lineage_trace.json` in
    [ui.perfetto.dev](https://ui.perfetto.dev/). When uploading to GCS for
    browser download, set `Content-Disposition: attachment` so clicking Download
    saves the file instead of opening raw JSON in a browser tab:

    ```bash
    gcloud storage cp \
      --content-disposition='attachment; filename="tunix-lineage-perfetto-trace.json"' \
      /tmp/lineage_trace.json gs://<BUCKET>/<PREFIX>/tunix-lineage-perfetto-trace.json
    ```

*   **Programmatic and agent analysis**: Import `parse_path` and `build_trace`
    from `tunix.rl.common.lineage_perfetto` (or inspect the
    output JSON's `traceEvents` list where `ph == "X"` are slices with
    `ts`/`dur` in microseconds and `ph == "i"` are raw instant events) to rank
    straggler trajectories, measure `weight_sync` / `trainer_workers` phase
    durations, or detect idle gaps and `ok == False` operations.

*   **Clock skew note**: Cross-machine slices (for example
    `engine.dispatch.rollout` on the orchestrator to `worker.received.generate`
    on a rollout worker) include host clock offset. Same-process slices (rollout
    episode turns, trainer ops, and coordinator-owned `weight_sync` rounds) use
    a single clock.
