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

"""Orchestrator-side reward for the native TimeLens trainer."""

from collections.abc import Sequence

from tunix.dist_rl.examples.vlm_rl.tasks import timelens


def reward_fn(
    prompts: Sequence[str],
    completions: Sequence[str],
    span: Sequence[tuple[float, float]],
    clipped: Sequence[bool | None] | None = None,
    mode: str = "train",
) -> list[float]:
  """Scores tIoU; zeroes truncated responses during train, keeps full score on eval."""
  del prompts
  if str(mode).lower() == "eval":
    truncated = [False] * len(completions)
  else:
    truncated = clipped if clipped is not None else [False] * len(completions)
  return [
      timelens.temporal_reward(completion, target, truncated=bool(cut))
      for completion, target, cut in zip(
          completions, span, truncated, strict=True
      )
  ]
