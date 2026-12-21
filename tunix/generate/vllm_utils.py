# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-NumPy utility functions for vLLM sampling and configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def get_topk_logprobs_from_vllm_output(
    logprobs: Sequence[dict[int, Any] | None] | None,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns the `[L, top_k]` most likely token ids and log probs per position.

  Args:
    logprobs: Per-position vLLM dicts mapping token id to `Logprob`, or `None` /
      empty on zero-token generations.
    top_k: Number of candidates to keep per position.

  Returns:
    `int32` ids and `float32` log probs, padded with `0` / `-inf` where a
    position has fewer than `top_k` candidates.
  """
  if not logprobs:
    return np.zeros((0, top_k), dtype=np.int32), np.empty(
        (0, top_k), dtype=np.float32
    )
  topk_ids = np.zeros((len(logprobs), top_k), dtype=np.int32)
  topk_logps = np.full((len(logprobs), top_k), -np.inf, dtype=np.float32)
  for t, candidates in enumerate(logprobs):
    if candidates is None:
      raise ValueError(f"Missing vLLM logprobs at position {t}.")
    best = sorted(
        candidates.items(), key=lambda kv: (-kv[1].logprob, kv[0])
    )[:top_k]
    topk_ids[t, : len(best)] = [token_id for token_id, _ in best]
    topk_logps[t, : len(best)] = [logprob.logprob for _, logprob in best]
  return topk_ids, topk_logps


def is_token_id_sequence(prompt: Any) -> bool:
  """Returns True if prompt is a 1D integer array or sequence of token IDs."""
  if isinstance(prompt, np.ndarray):
    return prompt.ndim == 1 and np.issubdtype(prompt.dtype, np.integer)
  return (
      isinstance(prompt, (list, tuple))
      and bool(prompt)
      and isinstance(prompt[0], (int, np.integer))
  )


def merge_additional_config(
    base: Mapping[str, Any] | None,
    override: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
  """Merges vLLM `additional_config` overrides onto a base config.

  Top-level keys in `override` replace those in `base`, except
  `maxtext_config`, whose entries are merged one level deep so that an override
  only replaces the MaxText settings it names.

  Args:
    base: The base `additional_config`, or None.
    override: Entries to apply on top of `base`, or None.

  Returns:
    The merged config, or None if both inputs are None or the merged config is
    empty.
  """
  if base is None and override is None:
    return None
  merged: dict[str, Any] = dict(base) if base is not None else {}
  if override:
    override_items = dict(override)
    if "maxtext_config" in override_items:
      override_maxtext_config = override_items.pop("maxtext_config")
      if override_maxtext_config is not None:
        merged["maxtext_config"] = {
            **(merged.get("maxtext_config") or {}),
            **override_maxtext_config,
        }
      else:
        merged["maxtext_config"] = None
    merged.update(override_items)
  return merged or None
