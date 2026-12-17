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
from tunix.deployment.launch import resolve_config
from tunix.examples.rl.deepswe import deepswe
from tunix.experimental.examples.deepswe_dist import sandbox_utils
from tunix.rl.infra.orchestrator import dataset_utils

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
) -> Iterator[dataset_utils.PromptItemsScope[dict[str, object]]]:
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
  use_agent_sandbox = env_kwargs["use_agent_sandbox"]
  if not isinstance(use_agent_sandbox, bool):
    raise TypeError(
        "env_kwargs['use_agent_sandbox'] must be a bool, got"
        f" {type(use_agent_sandbox).__name__}."
    )
  if not use_agent_sandbox:
    yield dataset_utils.PromptItemsScope(items=prompt_items)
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
    # Startup lookahead warms `0..initial_lookahead_steps` batches concurrently
    # in a single batched `LookaheadWarmer` reconcile (defaulting to
    # `max_staleness + 1` for training; `run_mode=eval` passes an explicit wave
    # lookahead). Each prompt's warm pool stays live until the program notifies
    # `on_prompt_finished(prompt_idx)`, supporting training (with or without
    # `drop_zero_variance_groups=True`) and evaluation without fixed batch-read
    # retention heuristics. Wrap with `itertools.islice` so `iter_dataset_async`
    # hitting EOF does not call `prewarm.close()` while final batches are still
    # rolling out; `closing()` tears pools down when the run ends.
    # TODO(atwigg): Apply checkpoint-resume `skip_count` to `prompt_items`
    # before constructing `PrewarmDatasetIterator` so resumed runs do not warm
    # and then unwarm skipped or non-admitted prompts before the first dispatch.
    if initial_lookahead_steps is None:
      initial_lookahead_steps = max_staleness + 1
    with contextlib.closing(
        sandbox_utils.PrewarmDatasetIterator(
            prompt_items,
            fleet=fleet,
            num_generations=num_generations,
            batch_size=batch_size,
            max_warmpool_replicas=max_warmpool_replicas,
            initial_lookahead_steps=initial_lookahead_steps,
            unwarm_on_exhaustion=False,
            scaffold=scaffold,
        )
    ) as prewarm:
      yield dataset_utils.PromptItemsScope(
          items=typing.cast(
              Iterable[dict[str, object]], itertools.islice(prewarm, None)
          ),
          on_prompt_finished=prewarm.finish_item,
      )
  finally:
    sandbox_utils.teardown_global_fleet(reap_run=True)


def prompt_items_context(
    hp: resolve_config.DistHyperParameters,
    prompt_items: grain.MapDataset[dict[str, object]],
) -> contextlib.AbstractContextManager[
    dataset_utils.PromptItemsScope[dict[str, object]]
]:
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
    #   - Pool retirement: each prompt's warm pool stays live until
    #     `EvalProgram` invokes `on_prompt_finished(prompt_idx)` after all
    #     `attempts` complete and are scored, avoiding premature eviction when
    #     straggler attempts queue behind faster prompts.
    batch_size = min(
        prompts_per_wave, max(1, _EVAL_BATCH_ATTEMPTS // attempts)
    )
    initial_lookahead_steps = math.ceil(prompts_per_wave / batch_size)
    return prewarm_sandboxes(
        prompt_items,
        batch_size=batch_size,
        num_generations=attempts,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=_MAX_CONCURRENCY,
        max_warmpool_replicas=attempts,
        initial_lookahead_steps=initial_lookahead_steps,
    )
  num_generations = int(grpo["num_generations"])
  round_sizes = grpo["adaptive_sampling_round_sizes"]
  peak_generations = (
      max(num_generations, *(int(s) for s in round_sizes))
      if round_sizes is not None
      else num_generations
  )
  return prewarm_sandboxes(
      prompt_items,
      batch_size=int(hp.config["batch_size"]),
      num_generations=peak_generations,
      max_staleness=int(grpo["off_policy_steps"]),
      env_kwargs=hp.config_mapping("env_kwargs"),
      max_concurrency=_MAX_CONCURRENCY,
      max_warmpool_replicas=peak_generations,
  )
