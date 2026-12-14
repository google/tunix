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

"""Common RL utilities package.

Lazily re-exports `tunix.rl.common.train_common` so existing `tunix.rl.common`
imports keep working without eagerly pulling JAX/Flax when this package is
imported. Reads, assignments, deletions, and `mock.patch` of a forwarded name on
`tunix.rl.common` act on `train_common`, so the code that uses the name sees the
change. New code should import `tunix.rl.common.train_common`.
"""

# TODO(noghabi): Remove the lazy `train_common` re-export once callers outside
# Tunix import `tunix.rl.common.train_common` directly.

from __future__ import annotations

import importlib
import sys
import types
from typing import Any, Final, TYPE_CHECKING

if TYPE_CHECKING:
  # pylint: disable=g-importing-member,g-import-not-at-top,unused-import
  from tunix.rl.common import train_common
  from tunix.rl.common.train_common import aggregate_loss
  from tunix.rl.common.train_common import align_routed_experts
  from tunix.rl.common.train_common import ArrayLike
  from tunix.rl.common.train_common import ArrayType
  from tunix.rl.common.train_common import build_positions_from_mask
  from tunix.rl.common.train_common import compute_chunked_logps
  from tunix.rl.common.train_common import compute_entropy_from_logits
  from tunix.rl.common.train_common import compute_kl_divergence
  from tunix.rl.common.train_common import compute_per_token_logps
  from tunix.rl.common.train_common import compute_sampler_trainer_agreement_jax
  from tunix.rl.common.train_common import compute_score
  from tunix.rl.common.train_common import compute_score_centering_correction
  from tunix.rl.common.train_common import decode_routed_experts_jax
  from tunix.rl.common.train_common import get_per_token_logps
  from tunix.rl.common.train_common import global_weighted_mean
  from tunix.rl.common.train_common import make_causal_attn_mask
  from tunix.rl.common.train_common import make_completion_mask
  from tunix.rl.common.train_common import make_pearson_metric
  from tunix.rl.common.train_common import mean_of_means
  from tunix.rl.common.train_common import MetricReducer
  from tunix.rl.common.train_common import model_call_contains
  from tunix.rl.common.train_common import np_make_completion_mask
  from tunix.rl.common.train_common import pad_to_length
  from tunix.rl.common.train_common import pad_topk
  from tunix.rl.common.train_common import PearsonMetric
  from tunix.rl.common.train_common import process_ids
  from tunix.rl.common.train_common import reduced_loss_agg
  from tunix.rl.common.train_common import RepeatIterable
  from tunix.rl.common.train_common import ROLLOUT_CORR_METRICS
  from tunix.rl.common.train_common import sampler_trainer_agreement
  from tunix.rl.common.train_common import segmented_count
  from tunix.rl.common.train_common import segmented_sum
  from tunix.rl.common.train_common import selective_log_softmax
  from tunix.rl.common.train_common import TrainExample
  from tunix.rl.common.train_common import UNSET_ROUTED_EXPERT
  # pylint: enable=g-importing-member,g-import-not-at-top,unused-import

_TRAIN_COMMON: Final[str] = "tunix.rl.common.train_common"

# The public names defined at the top level of `train_common`. They make up
# `__all__` and `dir()`, and match the `TYPE_CHECKING` imports above.
_EXPORTS: Final[frozenset[str]] = frozenset({
    "aggregate_loss",
    "align_routed_experts",
    "ArrayLike",
    "ArrayType",
    "build_positions_from_mask",
    "compute_chunked_logps",
    "compute_entropy_from_logits",
    "compute_kl_divergence",
    "compute_per_token_logps",
    "compute_sampler_trainer_agreement_jax",
    "compute_score",
    "compute_score_centering_correction",
    "decode_routed_experts_jax",
    "get_per_token_logps",
    "global_weighted_mean",
    "make_causal_attn_mask",
    "make_completion_mask",
    "make_pearson_metric",
    "mean_of_means",
    "MetricReducer",
    "model_call_contains",
    "np_make_completion_mask",
    "pad_to_length",
    "pad_topk",
    "PearsonMetric",
    "process_ids",
    "reduced_loss_agg",
    "RepeatIterable",
    "ROLLOUT_CORR_METRICS",
    "sampler_trainer_agreement",
    "segmented_count",
    "segmented_sum",
    "selective_log_softmax",
    "TrainExample",
    "UNSET_ROUTED_EXPERT",
})

# Every name defined at the top level of `train_common`, private ones included,
# since code outside Tunix reads some of them (for example `_metric_scalar`).
# This package forwards exactly these names. Other names, such as the modules
# `train_common` imports, are not forwarded, so a future sibling module of
# `train_common` can take any name. `tunix/tests/shim_test.py` checks both sets
# against `train_common`.
_FORWARDED: Final[frozenset[str]] = _EXPORTS | frozenset({
    "_AgreementMetricEntry",
    "_AgreementMetricValue",
    "_AgreementMetrics",
    "_aggregate_loss_segmented",
    "_apply_seq_error_threshold",
    "_call_contains_by_type",
    "_check_get_norm",
    "_compute_is_rs_weights",
    "_compute_per_token_logps_body",
    "_compute_per_token_logps_impl",
    "_compute_per_token_logps_jitted",
    "_compute_per_token_logps_zero_tim_jitted",
    "_COMPUTE_PER_TOKEN_LOGPS_STATIC_ARGNAMES",
    "_format_logp_outputs",
    "_metric_scalar",
    "_prepare_target_ids",
    "_reduced_loss_agg_segmented",
    "_resolve_segment_ids",
    "_seq_is_diagnostics",
    "_seq_stats",
    "_seq_to_tokens",
    "_token_agreement_metrics",
    "_with_reducers",
})

__all__ = tuple(sorted(_EXPORTS))


def _train_common() -> types.ModuleType:
  return importlib.import_module(_TRAIN_COMMON)


class _ForwardingModule(types.ModuleType):
  """Module type that writes forwarded names through to `train_common`.

  Code in Tunix calls `train_common`'s functions, so setting an exported name on
  this package alone would change nothing those callers see.
  """

  def __setattr__(self, name: str, value: Any) -> None:
    if name in _FORWARDED:
      setattr(_train_common(), name, value)
    else:
      super().__setattr__(name, value)

  def __delattr__(self, name: str) -> None:
    if name in _FORWARDED:
      delattr(_train_common(), name)
    else:
      super().__delattr__(name)


sys.modules[__name__].__class__ = _ForwardingModule


if not TYPE_CHECKING:

  def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    if name in _FORWARDED:
      return getattr(_train_common(), name)
    if name == "train_common":
      return _train_common()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:  # pylint: disable=invalid-name
  return sorted(set(globals()) | _EXPORTS)
