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
upcoming batches with `prewarm_sandboxes`.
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


@contextlib.contextmanager
def prewarm_sandboxes(
    prompt_items: grain.MapDataset[dict[str, object]],
    *,
    batch_size: int,
    num_generations: int,
    max_staleness: int,
    env_kwargs: Mapping[str, object],
    max_concurrency: int,
    max_warmpool_replicas: int,
) -> Iterator[Iterable[dict[str, object]]]:
  """Warms job-scoped `SandboxFleet` pools ahead of dispatch when enabled."""
  if isinstance(batch_size, bool) or batch_size <= 0:
    raise ValueError(f"batch_size must be positive, got {batch_size!r}.")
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
    # Derive both startup lookahead and previous-batch retention from
    # `DispatchWindow` capacity (`max_staleness + 1` batches) plus
    # `iter_dataset_async` read-ahead (`prefetch_size=batch_size`, i.e. 1 full
    # batch, plus up to 2 items parked in `admit()` / the dataset executor):
    #   - Startup lookahead: `max_staleness + 1` batches behind Batch 0, warming
    #     batches `0..max_staleness+1` concurrently (all startup batches plus
    #     one prefetch batch; trades batch-0 priority for parallel pool spinup).
    #   - Retained previous batches: with `trajectory_completion`, up to
    #     `2 * max_staleness` batches can advance past an in-flight straggler,
    #     plus `1` prefetched batch and `ceil(2 / batch_size)` parked items.
    # Wrap with `itertools.islice` so `iter_dataset_async` hitting EOF does not
    # call `prewarm.close()` while final batches are still rolling out;
    # `closing()` tears pools down when the run ends.
    # TODO(atwigg): Apply checkpoint-resume `skip_count` to `prompt_items`
    # before constructing `PrewarmDatasetIterator` so resumed runs do not
    # warm and unwarm skipped batches.
    initial_lookahead_steps = max_staleness + 1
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
  if hp.config["run_mode"] == "eval":
    # TODO(noghabi): Size and retain the pools for an evaluation pass, which
    # reads `eval_config.attempts_per_prompt` attempts per prompt as far ahead
    # as the in-flight limit allows rather than in training batches.
    raise ValueError(
        "experimental.examples.deepswe_dist.prewarm does not support"
        " run_mode=eval: its pools follow the training batches"
        " (batch_size, num_generations, off_policy_steps), not an evaluation"
        " pass."
    )
  grpo = hp.config_mapping("agentic_grpo_config")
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
