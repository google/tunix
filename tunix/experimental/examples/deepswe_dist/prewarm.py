# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MLPerf DeepSWE `data_module`: the DeepSWE records plus a sandbox prewarm.

The experimental DeepSWE rollout environment only acquires sandboxes from warm
pools the orchestrator created. `mlperf_35b_128_v5p.yaml` names this module as
its `data_module`: the orchestrator loads the records with `create_dataset` and
enters `prompt_items_context` around the run, which warms the sandbox pools of
upcoming batches (for training or `run_mode=eval`) with `prewarm_sandboxes`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import contextlib
import itertools
import math
import os
import typing

import grain
from tunix.dist_rl.examples.deepswe_dist import deepswe
from tunix.dist_rl.launch.common import resolve_config
from tunix.experimental.examples.deepswe_dist import sandbox_utils

# The records are the DeepSWE task records (`data_config`).
create_dataset = deepswe.create_dataset

# Sandbox creations the orchestrator's fleet may run at once.
_MAX_CONCURRENCY = 1024
# Target attempt count per eval prewarm chunk. Keeping
# `2 * batch_size * attempts <= 256 <= _MAX_CONCURRENCY` (for `attempts <= 128`)
# holds `init_global_fleet`'s effective concurrency at `_MAX_CONCURRENCY` and
# halves the worst-case eval warm-pool footprint compared to wave-sized batches.
_EVAL_BATCH_ATTEMPTS = 128


@contextlib.contextmanager
def prewarm_sandboxes(
    prompt_items: grain.MapDataset[dict[str, object]],
    *,
    batch_size: int,
    num_generations: int,
    max_staleness: int = 0,
    env_kwargs: Mapping[str, object],
    max_concurrency: int,
    max_warmpool_replicas: int,
    initial_lookahead_steps: int | None = None,
    retained_previous_batches: int | None = None,
) -> Iterator[Iterable[dict[str, object]]]:
  """Warms job-scoped `SandboxFleet` pools ahead of dispatch when enabled."""
  if isinstance(batch_size, bool) or batch_size <= 0:
    raise ValueError(f"batch_size must be positive, got {batch_size!r}.")
  if initial_lookahead_steps is not None and (
      isinstance(initial_lookahead_steps, bool) or initial_lookahead_steps <= 0
  ):
    raise ValueError(
        "initial_lookahead_steps must be positive when set, got"
        f" {initial_lookahead_steps!r}."
    )
  if retained_previous_batches is not None and (
      isinstance(retained_previous_batches, bool)
      or retained_previous_batches <= 0
  ):
    raise ValueError(
        "retained_previous_batches must be positive when set, got"
        f" {retained_previous_batches!r}."
    )
  use_agent_sandbox = env_kwargs["use_agent_sandbox"]
  if not isinstance(use_agent_sandbox, bool):
    raise TypeError(
        "env_kwargs['use_agent_sandbox'] must be a bool, got"
        f" {type(use_agent_sandbox).__name__}."
    )
  if not use_agent_sandbox:
    yield prompt_items
    return

  scaffold = env_kwargs["scaffold"]
  if not isinstance(scaffold, str) or not scaffold.strip():
    raise ValueError(
        f"env_kwargs['scaffold'] must be a non-empty str, got {scaffold!r}."
    )
  fleet = sandbox_utils.init_global_fleet(
      tasks=None,
      max_concurrency=max_concurrency,
      num_generations=num_generations,
      batch_size=batch_size,
      max_warmpool_replicas=max_warmpool_replicas,
      scaffold=scaffold,
      job_id=os.environ["ORCHESTRATOR_ID"],
      warm_on_init=False,
      teardown_on_exit=False,
  )
  try:
    # Default startup lookahead and previous-batch retention for training
    # (`DispatchWindow` capacity `max_staleness + 1` batches plus
    # `iter_dataset_async` read-ahead `prefetch_size=batch_size`, i.e. 1 full
    # batch, plus up to 2 items parked in `admit()` / the dataset executor):
    #   - Startup lookahead: `max_staleness + 1` batches behind Batch 0, warming
    #     batches `0..max_staleness+1` concurrently (all startup batches plus
    #     one prefetch batch; trades batch-0 priority for parallel pool spinup).
    #   - Retained previous batches: with `trajectory_completion`, up to
    #     `2 * max_staleness` batches can advance past an in-flight straggler,
    #     plus `1` prefetched batch and `ceil(2 / batch_size)` parked items.
    # Callers for other modes (such as `run_mode=eval` in
    # `prompt_items_context`) pass explicit bounds instead.
    # Wrap with `itertools.islice` so `iter_dataset_async` hitting EOF does not
    # call `prewarm.close()` while final batches are still rolling out;
    # `closing()` tears pools down when the run ends.
    # TODO(atwigg): Apply checkpoint-resume `skip_count` to `prompt_items`
    # before constructing `PrewarmDatasetIterator` so resumed runs do not
    # warm and unwarm skipped batches.
    if initial_lookahead_steps is None:
      initial_lookahead_steps = max_staleness + 1
    if retained_previous_batches is None:
      retained_previous_batches = (
          2 * max_staleness + 1 + math.ceil(2 / batch_size)
      )
    with contextlib.closing(
        sandbox_utils.PrewarmDatasetIterator(
            prompt_items,
            fleet=fleet,
            num_generations=num_generations,
            batch_size=batch_size,
            max_warmpool_replicas=max_warmpool_replicas,
            initial_lookahead_steps=initial_lookahead_steps,
            retained_previous_batches=retained_previous_batches,
            unwarm_on_exhaustion=False,
            scaffold=scaffold,
        )
    ) as prewarm:
      yield typing.cast(
          Iterable[dict[str, object]], itertools.islice(prewarm, None)
      )
  finally:
    sandbox_utils.teardown_global_fleet(reap_run=True)


def prompt_items_context(
    hp: resolve_config.DistHyperParameters,
    prompt_items: grain.MapDataset[dict[str, object]],
) -> contextlib.AbstractContextManager[Iterable[dict[str, object]]]:
  """`orchestrator.PromptItemsContext` that prewarms one pool per generation."""
  grpo = hp.config_mapping("agentic_grpo_config")
  if hp.config["run_mode"] == "eval":
    attempts = int(hp.config_mapping("eval_config")["attempts_per_prompt"])
    max_in_flight_attempts = int(grpo["max_concurrency"]) * int(
        hp.config_mapping("cluster_config")["rollout_replicas"]
    )
    prompts_per_wave = max(1, max_in_flight_attempts // attempts)
    # Chunk eval pools at `b <= B = prompts_per_wave` (`b * attempts <=
    # _EVAL_BATCH_ATTEMPTS` when `attempts <= _EVAL_BATCH_ATTEMPTS`) so
    # `init_global_fleet`'s `max(max_concurrency, 2 * b * attempts)` stays at
    # `_MAX_CONCURRENCY` (for `attempts <= 512`) instead of exceeding
    # `agent_sandbox_rl`'s ~2000 apiserver advisory:
    #   - Startup lookahead (`L0 = ceil(B / b)`): warms batches `0..L0`
    #     (`(L0 + 1) * b` prompts, i.e., Wave 0 plus one lookahead chunk) while
    #     workers start.
    #   - Retained previous batches (`R = ceil(2 * B / b)`): `EvalProgram`
    #     reads via `iter_dataset_async(..., prefetch_size=B)`, so after `c`
    #     prompts are dispatched the iterator has read at most `p <= c + B + 1`
    #     items (`B` queued + 1 parked in the producer). Batch `j` is evicted at
    #     read `p = (j + R + 1) * b + 1`, which requires
    #     `c >= (j + 1) * b + (R * b - B) >= (j + 1) * b + B`: at least one full
    #     eval wave (`B` prompts) dispatched after Batch `j`'s last prompt.
    #   - Worst-case steady-state warm footprint is `(R + 2) * b * attempts`
    #     (~`2 * max_in_flight_attempts + 2 * b * attempts` pods, capped by
    #     dataset size).
    #   - Routing caveat: unlike `StandardRLProgram`, `EvalProgram` has no
    #     staleness barrier, and `DefaultRouter` hashes `traj_id` to workers
    #     without load balancing, so at full `max_in_flight_attempts` some
    #     attempts can queue on a worker before `fleet.acquire()`. An acquire
    #     after eviction fails (failing the run when
    #     `eval_config.fail_on_failed_attempts` is true, the default).
    batch_size = min(
        prompts_per_wave, max(1, _EVAL_BATCH_ATTEMPTS // attempts)
    )
    initial_lookahead_steps = math.ceil(prompts_per_wave / batch_size)
    retained_previous_batches = math.ceil(2 * prompts_per_wave / batch_size)
    return prewarm_sandboxes(
        prompt_items,
        batch_size=batch_size,
        num_generations=attempts,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=_MAX_CONCURRENCY,
        max_warmpool_replicas=attempts,
        initial_lookahead_steps=initial_lookahead_steps,
        retained_previous_batches=retained_previous_batches,
    )
  if grpo["drop_zero_variance_groups"]:
    raise ValueError(
        "experimental.examples.deepswe_dist.prewarm does not support"
        " agentic_grpo_config.drop_zero_variance_groups=True: tied-group"
        " replacements advance PrewarmDatasetIterator past its fixed"
        " max_staleness retention window while straggler sandboxes are still"
        " active."
    )
  num_generations = int(grpo["num_generations"])
  return prewarm_sandboxes(
      prompt_items,
      batch_size=int(hp.config["batch_size"]),
      num_generations=num_generations,
      max_staleness=int(grpo["off_policy_steps"]),
      env_kwargs=hp.config_mapping("env_kwargs"),
      max_concurrency=_MAX_CONCURRENCY,
      max_warmpool_replicas=num_generations,
  )
