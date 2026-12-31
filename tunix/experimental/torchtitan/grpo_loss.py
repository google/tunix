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

"""GRPO loss computation, PyTorch policy loss registry, and sequence packing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import math
import threading
from typing import Any, TypeAlias, TypeVar, overload

import numpy as np
import torch
import torch.distributed as dist
from tunix.rl.algo import algorithm_config

AnyLossPluginT = TypeVar("AnyLossPluginT")

# Partition every `GRPOConfig` field between loss-path enforcement and
# orchestrator/rollout/advantage-only control so any newly added upstream field
# fails fast until explicitly audited here.
_LOSS_FIELDS_IMPLEMENTED: frozenset[str] = frozenset({
    "policy_loss_fn",
    "loss_algo",
    "loss_agg_mode",
    "epsilon",
    "epsilon_high",
    "epsilon_c",
    "beta",
    "temperature",
    "use_rollout_logps",
    "sampler_is",
    "sampler_is_threshold",
    "sampler_rs",
    "sampler_rs_min",
    "sampler_rs_max",
    "seq_logprob_error_threshold",
    "kl_loss_mode",
    "kl_clamp_value",
    "force_compute_kl",
    "score_centering",
    "score_centering_top_k",
    "score_centering_eps",
})

_FIELDS_IGNORED_BY_LOSS: frozenset[str] = frozenset({
    "algo_variant",
    "advantage_estimator",
    "mimo",
    "reward_mode",
    "num_generations",
    "num_iterations",
    "drop_zero_variance_groups",
    "max_consecutive_filtered_groups",
    "reward_num_workers",
    "reward_worker_timeout_seconds",
    "routed_experts_encode_mode",
    "routed_experts_num_experts",
})


TorchPolicyLoss: TypeAlias = algorithm_config.PolicyLossPlugin[torch.Tensor]


_TORCH_POLICY_LOSS_REGISTRY: dict[str, TorchPolicyLoss] = {}
_REGISTRY_LOCK = threading.Lock()


@overload
def register_torch_policy_loss(
    name: str,
    loss_plugin: TorchPolicyLoss,
    *,
    overwrite: bool = False,
) -> TorchPolicyLoss:
  ...


@overload
def register_torch_policy_loss(
    name: str,
    loss_plugin: None = None,
    *,
    overwrite: bool = False,
) -> Callable[[AnyLossPluginT], AnyLossPluginT]:
  ...


def register_torch_policy_loss(
    name: str,
    loss_plugin: TorchPolicyLoss | None = None,
    *,
    overwrite: bool = False,
) -> Any:
  """Registers a `TorchPolicyLoss` plugin by name or returns a decorator."""
  if not name or not isinstance(name, str):
    raise ValueError(f"Policy loss name must be a non-empty str, got {name!r}.")

  def _store(plugin_or_cls: Any) -> Any:
    plugin = (
        plugin_or_cls() if isinstance(plugin_or_cls, type) else plugin_or_cls
    )
    if not isinstance(plugin, algorithm_config.PolicyLossPlugin):
      raise TypeError(
          "Registered PyTorch policy loss must implement TorchPolicyLoss"
          f" (validate + __call__), got {type(plugin).__name__}."
      )
    with _REGISTRY_LOCK:
      if name in _TORCH_POLICY_LOSS_REGISTRY and not overwrite:
        raise ValueError(
            f"Torch policy loss {name!r} is already registered;"
            " pass overwrite=True to replace it."
        )
      _TORCH_POLICY_LOSS_REGISTRY[name] = plugin
    return plugin_or_cls

  if loss_plugin is not None:
    _store(loss_plugin)
    return loss_plugin
  return _store


def get_torch_policy_loss(name: str) -> TorchPolicyLoss:
  """Returns the registered `TorchPolicyLoss` plugin for `name`."""
  with _REGISTRY_LOCK:
    if name in _TORCH_POLICY_LOSS_REGISTRY:
      return _TORCH_POLICY_LOSS_REGISTRY[name]
    available = sorted(_TORCH_POLICY_LOSS_REGISTRY)
  raise ValueError(
      f"Unknown PyTorch policy loss {name!r}; registered losses: {available}."
  )


def list_torch_policy_losses() -> list[str]:
  """Lists all registered PyTorch policy loss names."""
  with _REGISTRY_LOCK:
    return sorted(_TORCH_POLICY_LOSS_REGISTRY)


def _merge_pearson_blocks(blocks: np.ndarray) -> np.ndarray:
  """Merges `(M, 6)` float64 Pearson stat blocks using Chan's parallel formula.

  Args:
    blocks: Array of shape `(M, 6)` with rows `[n, mean_x, mean_y, c_xy, c_xx,
      c_yy]`.

  Returns:
    Merged `(6,)` float64 vector `[total_n, mean_x, mean_y, c_xy, c_xx, c_yy]`.
  """
  arr = np.asarray(blocks, dtype=np.float64)
  if arr.ndim == 1:
    arr = arr[None, :]
  if arr.ndim != 2 or arr.shape[1] != 6:
    raise ValueError(
        f"_merge_pearson_blocks expects shape (M, 6), got {arr.shape}."
    )
  if arr.shape[0] == 0:
    return np.zeros(6, dtype=np.float64)

  ns = arr[:, 0]
  mean_xs = arr[:, 1]
  mean_ys = arr[:, 2]
  total_n = float(np.sum(ns))
  if total_n <= 0.0:
    return np.zeros(6, dtype=np.float64)

  idx = int(np.argmax(ns > 0))
  sx = mean_xs - mean_xs[idx]
  sy = mean_ys - mean_ys[idx]
  mean_sx = float(np.sum(ns * sx)) / total_n
  mean_sy = float(np.sum(ns * sy)) / total_n
  dx = sx - mean_sx
  dy = sy - mean_sy
  c_xy = float(np.sum(arr[:, 3] + ns * dx * dy))
  c_xx = float(np.sum(arr[:, 4] + ns * dx * dx))
  c_yy = float(np.sum(arr[:, 5] + ns * dy * dy))
  return np.array(
      [
          total_n,
          mean_xs[idx] + mean_sx,
          mean_ys[idx] + mean_sy,
          c_xy,
          c_xx,
          c_yy,
      ],
      dtype=np.float64,
  )


def _finalize_pearson_from_block(
    block: np.ndarray, min_denom: float = 1e-12
) -> float:
  """Computes scalar Pearson correlation from a merged `(6,)` stat block."""
  total_n, _, _, c_xy, c_xx, c_yy = block
  denom = max(math.sqrt(max(float(c_xx * c_yy), 0.0)), min_denom)
  if total_n <= 0.0 or denom == 0.0:
    return 0.0
  return float(c_xy / denom)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _AuxMetricStats:
  """Package-internal auxiliary metrics and explicit denominators for a batch."""

  valid_token_count: torch.Tensor | None = None
  valid_token_sums: Mapping[str, torch.Tensor] = dataclasses.field(
      default_factory=dict
  )
  active_seq_count: torch.Tensor | None = None
  active_seq_sums: Mapping[str, torch.Tensor] = dataclasses.field(
      default_factory=dict
  )
  max_metrics: Mapping[str, torch.Tensor] = dataclasses.field(
      default_factory=dict
  )
  min_metrics: Mapping[str, torch.Tensor] = dataclasses.field(
      default_factory=dict
  )
  pearson_blocks: Mapping[str, torch.Tensor] = dataclasses.field(
      default_factory=dict
  )

  def __post_init__(self) -> None:
    if self.valid_token_sums and self.valid_token_count is None:
      raise ValueError(
          "_AuxMetricStats.valid_token_count is required when"
          " valid_token_sums is non-empty."
      )
    if self.active_seq_sums and self.active_seq_count is None:
      raise ValueError(
          "_AuxMetricStats.active_seq_count is required when"
          " active_seq_sums is non-empty."
      )


def _require_scalar_tensor(name: str, val: torch.Tensor) -> None:
  if val.ndim != 0:
    raise ValueError(
        f"{name} must be a 0D scalar torch.Tensor, got shape"
        f" {tuple(val.shape)}."
    )


def _require_scalar_dict(
    prefix: str, items: Mapping[str, torch.Tensor]
) -> None:
  for k, v in items.items():
    _require_scalar_tensor(f"{prefix}[{k!r}]", v)


def _accumulate_scalar(
    acc: torch.Tensor | None, val: torch.Tensor
) -> torch.Tensor:
  v_det = val.detach().to(dtype=torch.float32)
  if acc is None:
    return v_det.clone()
  acc += v_det
  return acc


def _accumulate_sum_dict(
    bucket: dict[str, torch.Tensor], items: Mapping[str, torch.Tensor]
) -> None:
  for k, v in items.items():
    v_det = v.detach().to(dtype=torch.float32)
    if k not in bucket:
      bucket[k] = v_det.clone()
    else:
      bucket[k] += v_det


class StepMetricAccumulator:
  """Accumulates microbatch metrics and reduces them across data-parallel ranks."""

  def __init__(self) -> None:
    self._loss_sum: torch.Tensor | None = None
    self._denom: torch.Tensor | None = None
    self._token_denom: torch.Tensor | None = None
    self._entropy_sum: torch.Tensor | None = None
    self._entropy_denom: torch.Tensor | None = None
    self._valid_token_count: torch.Tensor | None = None
    self._active_seq_count: torch.Tensor | None = None
    self._token_metric_sums: dict[str, torch.Tensor] = {}
    self._valid_token_metric_sums: dict[str, torch.Tensor] = {}
    self._active_seq_metric_sums: dict[str, torch.Tensor] = {}
    self._metric_maxs: dict[str, torch.Tensor] = {}
    self._metric_mins: dict[str, torch.Tensor] = {}
    self._metric_pearsons: dict[str, list[torch.Tensor]] = {}

  @property
  def is_empty(self) -> bool:
    return self._loss_sum is None

  def _validate_add_inputs(
      self,
      loss_out: algorithm_config.PolicyLossOutput[torch.Tensor],
      resolved_token_denom: torch.Tensor,
      entropy_sum: torch.Tensor | None,
      entropy_denom: torch.Tensor | None,
      aux_stats: _AuxMetricStats | None,
  ) -> None:
    """Validates all incoming tensor shapes before mutating accumulator state."""
    _require_scalar_tensor("PolicyLossOutput.loss_sum", loss_out.loss_sum)
    _require_scalar_tensor("PolicyLossOutput.denominator", loss_out.denominator)
    _require_scalar_tensor("token_denom", resolved_token_denom)
    if entropy_sum is not None and entropy_denom is not None:
      _require_scalar_tensor("entropy_sum", entropy_sum)
      _require_scalar_tensor("entropy_denom", entropy_denom)
    _require_scalar_dict("PolicyLossOutput.metrics", loss_out.metrics)

    if aux_stats is None:
      return
    if aux_stats.valid_token_count is not None:
      _require_scalar_tensor(
          "_AuxMetricStats.valid_token_count", aux_stats.valid_token_count
      )
    if aux_stats.active_seq_count is not None:
      _require_scalar_tensor(
          "_AuxMetricStats.active_seq_count", aux_stats.active_seq_count
      )
    _require_scalar_dict(
        "_AuxMetricStats.valid_token_sums", aux_stats.valid_token_sums
    )
    _require_scalar_dict(
        "_AuxMetricStats.active_seq_sums", aux_stats.active_seq_sums
    )
    _require_scalar_dict("_AuxMetricStats.max_metrics", aux_stats.max_metrics)
    _require_scalar_dict("_AuxMetricStats.min_metrics", aux_stats.min_metrics)
    for k, v in aux_stats.pearson_blocks.items():
      if v.shape != (6,):
        raise ValueError(
            f"_AuxMetricStats.pearson_blocks[{k!r}] must have shape (6,), got"
            f" {tuple(v.shape)}."
        )

  def add(
      self,
      loss_out: algorithm_config.PolicyLossOutput[torch.Tensor],
      *,
      token_denom: torch.Tensor | None = None,
      entropy_sum: torch.Tensor | None = None,
      entropy_denom: torch.Tensor | None = None,
      aux_stats: _AuxMetricStats | None = None,
  ) -> None:
    """Accumulates one microbatch's detached loss and metric tensors."""
    if (entropy_sum is None) != (entropy_denom is None):
      raise ValueError(
          "entropy_sum and entropy_denom must either both be provided or both"
          " be None."
      )

    if token_denom is not None:
      resolved_token_denom = token_denom
    elif loss_out.token_denom is not None:
      resolved_token_denom = loss_out.token_denom
    else:
      resolved_token_denom = torch.tensor(
          1.0, dtype=torch.float32, device=loss_out.loss_sum.device
      )

    self._validate_add_inputs(
        loss_out, resolved_token_denom, entropy_sum, entropy_denom, aux_stats
    )

    self._loss_sum = _accumulate_scalar(self._loss_sum, loss_out.loss_sum)
    self._denom = _accumulate_scalar(self._denom, loss_out.denominator)
    self._token_denom = _accumulate_scalar(
        self._token_denom, resolved_token_denom
    )

    if entropy_sum is not None and entropy_denom is not None:
      self._entropy_sum = _accumulate_scalar(self._entropy_sum, entropy_sum)
      self._entropy_denom = _accumulate_scalar(
          self._entropy_denom, entropy_denom
      )

    _accumulate_sum_dict(self._token_metric_sums, loss_out.metrics)

    if aux_stats is None:
      return

    if aux_stats.valid_token_count is not None:
      self._valid_token_count = _accumulate_scalar(
          self._valid_token_count, aux_stats.valid_token_count
      )
    if aux_stats.active_seq_count is not None:
      self._active_seq_count = _accumulate_scalar(
          self._active_seq_count, aux_stats.active_seq_count
      )
    _accumulate_sum_dict(
        self._valid_token_metric_sums, aux_stats.valid_token_sums
    )
    _accumulate_sum_dict(
        self._active_seq_metric_sums, aux_stats.active_seq_sums
    )

    for k, v in aux_stats.max_metrics.items():
      v_det = v.detach().to(dtype=torch.float32)
      if k not in self._metric_maxs:
        self._metric_maxs[k] = v_det.clone()
      else:
        self._metric_maxs[k] = torch.maximum(self._metric_maxs[k], v_det)

    for k, v in aux_stats.min_metrics.items():
      v_det = v.detach().to(dtype=torch.float32)
      if k not in self._metric_mins:
        self._metric_mins[k] = v_det.clone()
      else:
        self._metric_mins[k] = torch.minimum(self._metric_mins[k], v_det)

    for k, v in aux_stats.pearson_blocks.items():
      if k not in self._metric_pearsons:
        self._metric_pearsons[k] = []
      self._metric_pearsons[k].append(v.detach())

  def _reduce_sum_metrics(
      self,
      *,
      device: torch.device,
      dp_group: dist.ProcessGroup | None,
      is_distributed: bool,
  ) -> tuple[float, float, dict[str, float]]:
    """Reduces accumulated loss, token denom, and sum-weighted metrics."""
    assert self._loss_sum is not None
    assert self._denom is not None
    assert self._token_denom is not None

    has_entropy = self._entropy_sum is not None
    has_valid_token_count = self._valid_token_count is not None
    has_active_seq_count = self._active_seq_count is not None
    token_sum_keys = sorted(self._token_metric_sums.keys())
    valid_token_sum_keys = sorted(self._valid_token_metric_sums.keys())
    active_seq_sum_keys = sorted(self._active_seq_metric_sums.keys())

    sum_tensors: list[torch.Tensor] = [
        self._loss_sum,
        self._denom,
        self._token_denom,
    ]
    if has_entropy:
      assert self._entropy_sum is not None
      assert self._entropy_denom is not None
      sum_tensors.extend((self._entropy_sum, self._entropy_denom))
    if has_valid_token_count:
      assert self._valid_token_count is not None
      sum_tensors.append(self._valid_token_count)
    if has_active_seq_count:
      assert self._active_seq_count is not None
      sum_tensors.append(self._active_seq_count)
    sum_tensors.extend(self._token_metric_sums[k] for k in token_sum_keys)
    sum_tensors.extend(
        self._valid_token_metric_sums[k] for k in valid_token_sum_keys
    )
    sum_tensors.extend(
        self._active_seq_metric_sums[k] for k in active_seq_sum_keys
    )

    sum_stats = torch.stack(
        [t.to(dtype=torch.float32, device=device) for t in sum_tensors]
    )
    if is_distributed:
      dist.all_reduce(sum_stats, op=dist.ReduceOp.SUM, group=dp_group)

    sum_list = sum_stats.tolist()
    global_loss_sum = sum_list[0]
    global_denom = sum_list[1]
    global_token_denom = sum_list[2]
    offset = 3

    global_entropy_sum: float | None = None
    global_entropy_denom: float | None = None
    if has_entropy:
      global_entropy_sum = sum_list[offset]
      global_entropy_denom = sum_list[offset + 1]
      offset += 2

    global_valid_token_count: float | None = None
    if has_valid_token_count:
      global_valid_token_count = sum_list[offset]
      offset += 1

    global_active_seq_count: float | None = None
    if has_active_seq_count:
      global_active_seq_count = sum_list[offset]
      offset += 1

    n_tok = len(token_sum_keys)
    n_vt = len(valid_token_sum_keys)
    n_as = len(active_seq_sum_keys)
    token_sums = sum_list[offset : offset + n_tok]
    offset += n_tok
    valid_token_sums = sum_list[offset : offset + n_vt]
    offset += n_vt
    active_seq_sums = sum_list[offset : offset + n_as]

    token_d = max(global_token_denom, 1.0)
    metrics: dict[str, float] = {
        k: val / token_d for k, val in zip(token_sum_keys, token_sums)
    }

    if valid_token_sum_keys:
      assert global_valid_token_count is not None
      valid_token_d = max(global_valid_token_count, 1.0)
      for k, val in zip(valid_token_sum_keys, valid_token_sums):
        metrics[k] = val / valid_token_d

    if active_seq_sum_keys:
      assert global_active_seq_count is not None
      active_seq_d = max(global_active_seq_count, 1.0)
      for k, val in zip(active_seq_sum_keys, active_seq_sums):
        metrics[k] = val / active_seq_d

    if global_entropy_sum is not None and global_entropy_denom is not None:
      metrics.setdefault(
          "entropy", global_entropy_sum / max(global_entropy_denom, 1.0)
      )

    return global_loss_sum, global_denom, metrics

  def _reduce_extrema_metrics(
      self,
      *,
      device: torch.device,
      dp_group: dist.ProcessGroup | None,
      is_distributed: bool,
  ) -> dict[str, float]:
    """Reduces accumulated min and max metrics across ranks."""
    metrics: dict[str, float] = {}
    max_keys = sorted(self._metric_maxs.keys())
    if max_keys:
      max_stats = torch.stack(
          [
              self._metric_maxs[k].to(dtype=torch.float32, device=device)
              for k in max_keys
          ]
      )
      if is_distributed:
        dist.all_reduce(max_stats, op=dist.ReduceOp.MAX, group=dp_group)
      for k, val in zip(max_keys, max_stats.tolist()):
        metrics[k] = val

    min_keys = sorted(self._metric_mins.keys())
    if min_keys:
      min_stats = torch.stack(
          [
              self._metric_mins[k].to(dtype=torch.float32, device=device)
              for k in min_keys
          ]
      )
      if is_distributed:
        dist.all_reduce(min_stats, op=dist.ReduceOp.MIN, group=dp_group)
      for k, val in zip(min_keys, min_stats.tolist()):
        metrics[k] = 0.0 if (math.isinf(val) and val > 0.0) else val
    return metrics

  def _reduce_pearson_metrics(
      self,
      *,
      device: torch.device,
      dp_group: dist.ProcessGroup | None,
      is_distributed: bool,
  ) -> dict[str, float]:
    """Reduces accumulated Pearson sufficient-statistic blocks across ranks."""
    pearson_keys = sorted(self._metric_pearsons.keys())
    if not pearson_keys:
      return {}

    local_merged_rows = [
        _merge_pearson_blocks(
            torch.stack(
                [
                    t.detach().cpu().to(dtype=torch.float64)
                    for t in self._metric_pearsons[k]
                ]
            ).numpy()
        )
        for k in pearson_keys
    ]
    local_pearson_np = np.stack(local_merged_rows, axis=0)
    if not is_distributed:
      return {
          k: _finalize_pearson_from_block(local_pearson_np[idx])
          for idx, k in enumerate(pearson_keys)
      }

    assert dp_group is not None
    world_size = dist.get_world_size(dp_group)
    local_pearson_i32 = np.ascontiguousarray(
        local_pearson_np, dtype=np.float64
    ).view(np.int32)
    local_pearson_t = torch.from_numpy(local_pearson_i32).to(device=device)
    gathered_pearsons = [
        torch.empty_like(local_pearson_t) for _ in range(world_size)
    ]
    dist.all_gather(gathered_pearsons, local_pearson_t, group=dp_group)
    gathered_np = np.stack(
        [
            np.ascontiguousarray(g.cpu().numpy(), dtype=np.int32).view(
                np.float64
            )
            for g in gathered_pearsons
        ],
        axis=0,
    )
    return {
        k: _finalize_pearson_from_block(
            _merge_pearson_blocks(gathered_np[:, idx, :])
        )
        for idx, k in enumerate(pearson_keys)
    }

  def reduce(
      self,
      *,
      device: torch.device,
      dp_group: dist.ProcessGroup | None = None,
  ) -> tuple[float, float, dict[str, float]]:
    """Reduces accumulated tensors across `dp_group` and returns host floats."""
    if self.is_empty:
      raise RuntimeError(
          "StepMetricAccumulator.reduce called with no accumulated"
          " microbatches."
      )

    is_distributed = dp_group is not None and dist.get_world_size(dp_group) > 1
    global_loss_sum, global_denom, metrics = self._reduce_sum_metrics(
        device=device, dp_group=dp_group, is_distributed=is_distributed
    )
    metrics.update(
        self._reduce_extrema_metrics(
            device=device, dp_group=dp_group, is_distributed=is_distributed
        )
    )
    metrics.update(
        self._reduce_pearson_metrics(
            device=device, dp_group=dp_group, is_distributed=is_distributed
        )
    )
    return global_loss_sum, global_denom, metrics

  def reset(self) -> None:
    """Clears all accumulated microbatch state for the next optimizer step."""
    self._loss_sum = None
    self._denom = None
    self._token_denom = None
    self._entropy_sum = None
    self._entropy_denom = None
    self._valid_token_count = None
    self._active_seq_count = None
    self._token_metric_sums.clear()
    self._valid_token_metric_sums.clear()
    self._active_seq_metric_sums.clear()
    self._metric_maxs.clear()
    self._metric_mins.clear()
    self._metric_pearsons.clear()


def validate_active_prompts(
    prompt_mask: np.ndarray,
    completion_mask: np.ndarray | None = None,
) -> np.ndarray:
  """Validates prompt lengths and returns effective prompt lengths for compaction.

  When `completion_mask` is provided, all-zero `FAILED` tombstone rows
  (`prompt_len <= 0` and no non-zero completion tokens) are tolerated and given
  effective length `1` so slot `0` stays padded during static gather.

  Args:
    prompt_mask: `[B, P]` mask with > 0 for valid prompt tokens.
    completion_mask: Optional `[B, R]` mask with > 0 for valid completion
      tokens.

  Returns:
    `[B]` int64 array of effective prompt lengths (`>= 1`).
  """
  prompt_lens = (prompt_mask > 0).sum(axis=1).astype(np.int64)
  if completion_mask is None:
    if np.any(prompt_lens <= 0):
      raise ValueError(
          "Every RL prompt must have >= 1 valid token; found row with"
          " prompt_len <= 0."
      )
    return prompt_lens

  has_completion = (completion_mask > 0).any(axis=1)
  if np.any((prompt_lens <= 0) & has_completion):
    raise ValueError(
        "Every active RL prompt must have >= 1 valid token; found row with"
        " prompt_len <= 0 and non-zero completion_mask."
    )
  return np.maximum(prompt_lens, 1)


def compact_left_padded_batch_np(
    prompt_ids: np.ndarray,
    prompt_mask: np.ndarray,
    completion_ids: np.ndarray,
    pad_id: int,
    total_length: int | None = None,
    completion_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Compacts left-padded prompt + right-padded completion into right-padded stream.

  Performs vectorized CPU compaction without Python for loops.

  Args:
    prompt_ids: [B, P] left-padded prompt token IDs.
    prompt_mask: [B, P] prompt mask (1 for valid prompt token, 0 for pad).
    completion_ids: [B, R] completion token IDs.
    pad_id: Pad token identifier.
    total_length: Optional total padded sequence length.
    completion_mask: Optional [B, R] mask used to tolerate FAILED tombstones.

  Returns:
    compact_tokens: [B, L] right-padded concatenated sequence tokens.
    positions: [B, L] causal sequential positions.
    prompt_lens: [B] valid prompt length P_i per row (1 for tombstones).
  """
  batch_size, prompt_width = prompt_ids.shape
  _, completion_width = completion_ids.shape
  eff_total = (
      total_length
      if total_length is not None
      else (max(prompt_width, 1) + completion_width)
  )

  valid_prompt_mask = prompt_mask > 0
  prompt_lens = validate_active_prompts(prompt_mask, completion_mask)
  if np.any(prompt_lens + completion_width > eff_total):
    raise ValueError(
        f"Compacted sequence length exceeds total_length={eff_total}:"
        f" max_prompt_len={int(prompt_lens.max())},"
        f" completion_width={completion_width}."
    )

  compact_tokens = np.full(
      (batch_size, eff_total), pad_id, dtype=prompt_ids.dtype
  )

  row_idx, col_idx = np.nonzero(valid_prompt_mask)
  within_row_pos = np.cumsum(valid_prompt_mask, axis=1)[row_idx, col_idx] - 1
  compact_tokens[row_idx, within_row_pos] = prompt_ids[row_idx, col_idx]

  comp_cols = prompt_lens[:, None] + np.arange(completion_width)[None, :]
  batch_idx = np.arange(batch_size)[:, None]
  compact_tokens[batch_idx, comp_cols] = completion_ids

  positions = np.tile(np.arange(eff_total, dtype=np.int64), batch_size)
  return compact_tokens, positions, prompt_lens


def extract_completion_logits(
    logits: torch.Tensor,
    prompt_lens: torch.Tensor,
    completion_width: int,
) -> torch.Tensor:
  """Extracts the R completion logits from the model output using static-shape gather.

  Args:
    logits: [B, L, V] logits from the model forward.
    prompt_lens: [B] valid prompt lengths P_i for each row.
    completion_width: Number of completion tokens R.

  Returns:
    [B, R, V] extracted logits for completion tokens.
  """
  offsets = torch.arange(
      completion_width, device=logits.device, dtype=torch.int64
  ).unsqueeze(0)
  prompt_lens_dev = prompt_lens.to(
      dtype=torch.int64, device=logits.device
  ).unsqueeze(1)
  gather_idx = (
      (prompt_lens_dev - 1 + offsets)
      .unsqueeze(-1)
      .expand(-1, -1, logits.shape[-1])
  )
  return torch.gather(logits, dim=1, index=gather_idx)


def _prepare_logits_f32(
    logits: torch.Tensor, temperature: float
) -> torch.Tensor:
  """Scales logits by temperature in float32, clamping and replacing NaNs."""
  logits_f32 = logits.to(torch.float32)
  if temperature != 1.0 and temperature > 0:
    logits_f32 = logits_f32 / temperature
  return torch.where(
      torch.isnan(logits_f32),
      torch.tensor(-1e9, dtype=torch.float32, device=logits_f32.device),
      torch.clamp(logits_f32, min=-1e9, max=1e9),
  )


def compute_selective_log_softmax(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
  """Computes selective log probabilities for target tokens in float32.

  Matches Tunix `selective_log_softmax` bit-for-bit:
    logits_f32 = clamp(where(isnan, -1e9, logits), -1e9, 1e9)
    normalizer = logsumexp(logits_f32, dim=-1)
    target_logits - normalizer

  Args:
    logits: [B, R, V] logits.
    target_ids: [B, R] target token IDs.
    temperature: Scaling temperature.

  Returns:
    [B, R] log probabilities.
  """
  logits_f32 = _prepare_logits_f32(logits, temperature)
  target_ids_expanded = target_ids.to(torch.int64).unsqueeze(-1)
  target_logits = torch.gather(
      logits_f32, dim=-1, index=target_ids_expanded
  ).squeeze(-1)
  normalizer = torch.logsumexp(logits_f32, dim=-1)
  return target_logits - normalizer


def compute_selective_log_softmax_and_entropy(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Computes selective log probabilities and detached per-token entropy.

  Matches Tunix `selective_log_softmax` and `common.compute_entropy_from_logits`
  without retaining extra autograd graph state for entropy.

  Args:
    logits: [B, R, V] logits.
    target_ids: [B, R] target token IDs.
    temperature: Scaling temperature.

  Returns:
    Tuple `(logps, entropy)` both of shape `[B, R]` in float32.
  """
  logits_f32 = _prepare_logits_f32(logits, temperature)
  target_ids_expanded = target_ids.to(torch.int64).unsqueeze(-1)
  target_logits = torch.gather(
      logits_f32, dim=-1, index=target_ids_expanded
  ).squeeze(-1)
  normalizer = torch.logsumexp(logits_f32, dim=-1)
  logps = target_logits - normalizer
  with torch.no_grad():
    logits_d = logits_f32.detach()
    comp_len = logits_d.shape[1]
    if comp_len == 0:
      entropy = torch.zeros(
          (logits_d.shape[0], 0), dtype=torch.float32, device=logits_d.device
      )
    else:
      chunk_size = 256
      ent_chunks: list[torch.Tensor] = []
      for start in range(0, comp_len, chunk_size):
        end = start + chunk_size
        # Compute log_softmax per chunk rather than subtracting `normalizer`
        # so clamped all-NaN `-1e9` rows do not suffer float32 cancellation
        # (`-1e9 + log(V) == -1e9`), while bounding peak HBM by chunk size.
        log_probs = torch.nn.functional.log_softmax(
            logits_d[:, start:end, :], dim=-1
        )
        probs = log_probs.exp()
        probs.mul_(log_probs)
        ent_chunks.append(-torch.sum(probs, dim=-1))
      entropy = (
          ent_chunks[0]
          if len(ent_chunks) == 1
          else torch.cat(ent_chunks, dim=1)
      )
  return logps, entropy


def aggregate_per_token_metric(
    values: torch.Tensor,
    completion_mask: torch.Tensor,
    loss_agg_mode: str,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Aggregates a `[B, R]` per-token tensor into `(unreduced_sum, denominator)`.

  Args:
    values: `[B, R]` per-token values.
    completion_mask: `[B, R]` completion mask.
    loss_agg_mode: `"token-mean"` or `"sequence-mean-token-mean"`.
    active_mask: Optional `[B, R]` boolean mask controlling which entries of
      `values` contribute to the numerator (defaults to `completion_mask > 0`),
      while keeping `completion_mask` for the token/sequence denominators.
      Callers pass this to drop non-finite tokens (e.g., tokens with NaN/Inf
      upstream logps or per-token entropy) without recomputing it from `values`
      alone or altering the denominator.

  Returns:
    Tuple `(unreduced_sum, denominator)` matching
    `common.aggregate_loss(...)`.
  """
  mask = active_mask if active_mask is not None else (completion_mask > 0)
  zero = torch.tensor(0.0, dtype=torch.float32, device=values.device)
  masked_values = torch.where(mask, values.to(torch.float32), zero)
  if loss_agg_mode == "token-mean":
    return (
        torch.sum(masked_values),
        torch.sum(completion_mask.to(torch.float32)),
    )
  if loss_agg_mode == "sequence-mean-token-mean":
    seq_mask = completion_mask.sum(dim=-1).to(torch.float32)
    return (
        torch.sum(masked_values.sum(dim=-1) / torch.clamp(seq_mask, min=1.0)),
        torch.sum((seq_mask > 0).to(torch.float32)),
    )
  raise ValueError(f"Unsupported loss_agg_mode: {loss_agg_mode!r}")


def compute_kl_divergence(
    per_token_logps: torch.Tensor,
    ref_per_token_logps: torch.Tensor,
    method: str = "low_var_kl",
    clamp_value: float | None = None,
) -> torch.Tensor:
  """Computes per-token KL divergence matching Tunix `common.compute_kl_divergence`.

  Args:
    per_token_logps: [B, R] policy logps.
    ref_per_token_logps: [B, R] reference logps.
    method: "low_var_kl", "mse_kl", or "kl". Defaults to "low_var_kl".
    clamp_value: Optional clamp on divergence.

  Returns:
    [B, R] per-token KL divergence.
  """
  p = per_token_logps.to(torch.float32)
  r = ref_per_token_logps.to(torch.float32)

  p = torch.where(
      torch.isnan(p),
      torch.tensor(-100.0, dtype=torch.float32, device=p.device),
      torch.clamp(p, min=-100.0, max=100.0),
  )
  r = torch.where(
      torch.isnan(r),
      torch.tensor(-100.0, dtype=torch.float32, device=r.device),
      torch.clamp(r, min=-100.0, max=100.0),
  )

  if method == "kl":
    kl = p - r
  elif method == "mse_kl":
    kl = 0.5 * torch.square(p - r)
  elif method == "low_var_kl":
    diff = torch.clamp(r - p, min=-20.0, max=20.0)
    kl = torch.exp(diff) - diff - 1.0
  else:
    raise ValueError(f"Unsupported KL method: {method!r}")

  if clamp_value is not None:
    kl = torch.clamp(kl, min=-clamp_value, max=clamp_value)
  return kl


def _compute_sampler_agreement_torch(
    rollout_logps: torch.Tensor,
    trainer_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    sampler_is: str | None,
    sampler_is_threshold: float | None,
) -> tuple[dict[str, torch.Tensor], _AuxMetricStats, torch.Tensor | None]:
  """Computes fused sampler-vs-trainer agreement metrics and token IS weights.

  Matches `tunix.rl.common.compute_sampler_trainer_agreement_jax` for
  `sampler_is in (None, "token")` with `sampler_rs=None` and
  `seq_logprob_error_threshold=None`.

  Args:
    rollout_logps: `[B, R]` rollout log-probabilities from the sampler.
    trainer_logps: `[B, R]` current trainer policy log-probabilities.
    completion_mask: `[B, R]` completion mask with > 0 for active tokens.
    sampler_is: Importance sampling mode (`None` or `"token"`).
    sampler_is_threshold: Optional upper clip threshold on token IS ratios.

  Returns:
    Tuple `(sa_token_metrics, sa_aux, computed_is_weights)` where
    `sa_token_metrics` maps token-mean metric names to unreduced device scalar
    tensors, `sa_aux` holds auxiliary reductions/denominators, and
    `computed_is_weights` is detached `[B, R]` float32 IS weights or `None`.
  """
  device = trainer_logps.device
  zero = torch.tensor(0.0, dtype=torch.float32, device=device)
  rollout_f32 = rollout_logps.to(torch.float32)
  trainer_f32 = trainer_logps.detach().to(torch.float32)

  asst_mask = completion_mask > 0
  asst_mask_f = asst_mask.to(torch.float32)
  finite_logps = torch.isfinite(rollout_f32) & torch.isfinite(trainer_f32)
  valid_tok = asst_mask & finite_logps
  valid_tok_f = valid_tok.to(torch.float32)
  safe_rollout = torch.where(valid_tok, rollout_f32, zero)
  safe_trainer = torch.where(valid_tok, trainer_f32, zero)

  valid_token_count = torch.sum(valid_tok_f)
  safe_valid_count = torch.clamp(valid_token_count, min=1.0)
  has_elems = rollout_f32.numel() > 0

  diff = torch.abs(safe_rollout - safe_trainer)
  logp_diff_sum = torch.sum(diff * valid_tok_f)
  logp_diff_max = (
      torch.max(torch.where(valid_tok, diff, zero)) if has_elems else zero
  )

  token_mult_err = torch.exp(torch.clamp(diff, max=20.0))
  mult_prob_error_sum = torch.sum(token_mult_err * valid_tok_f)
  mult_prob_error_max = (
      torch.max(torch.where(valid_tok, token_mult_err, zero))
      if has_elems
      else zero
  )

  rp = torch.exp(safe_rollout)
  tp = torch.exp(safe_trainer)
  prob_diff = torch.abs(rp - tp)
  prob_diff_sum = torch.sum(prob_diff * valid_tok_f)
  prob_diff_max = (
      torch.max(torch.where(valid_tok, prob_diff, zero))
      if has_elems
      else zero
  )

  rp_mean = torch.sum(rp * valid_tok_f) / safe_valid_count
  tp_mean = torch.sum(tp * valid_tok_f) / safe_valid_count
  rp_d = (rp - rp_mean) * valid_tok_f
  tp_d = (tp - tp_mean) * valid_tok_f
  pearson_block = torch.stack([
      valid_token_count,
      rp_mean,
      tp_mean,
      torch.sum(rp_d * tp_d),
      torch.sum(rp_d * rp_d),
      torch.sum(tp_d * tp_d),
  ])

  log_ratio = torch.where(valid_tok, safe_trainer - safe_rollout, zero)
  token_ratio = torch.where(
      valid_tok, torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0)), zero
  )
  seq_cnt = torch.sum(asst_mask_f, dim=-1, keepdim=True)
  seq_sum = torch.sum(log_ratio * asst_mask_f, dim=-1, keepdim=True)
  active_seq = seq_cnt > 0
  active_seq_f = active_seq.to(torch.float32)
  active_seq_count = torch.sum(active_seq_f)
  seq_mean_log_ratio = seq_sum / torch.clamp(seq_cnt, min=1.0)
  seq_kl = -seq_mean_log_ratio
  seq_geo_ratio = torch.exp(
      torch.clamp(seq_mean_log_ratio, min=-20.0, max=20.0)
  )
  if active_seq.numel() > 0:
    seq_geo_ratio_max = torch.where(
        torch.any(active_seq),
        torch.max(torch.where(active_seq, seq_geo_ratio, zero)),
        zero,
    )
  else:
    seq_geo_ratio_max = zero

  sa_token_metrics: dict[str, torch.Tensor] = {}
  max_metrics: dict[str, torch.Tensor] = {
      "rollout_corr/logp_diff_max": logp_diff_max,
      "rollout_corr/mult_prob_error_max": mult_prob_error_max,
      "rollout_corr/prob_diff_max": prob_diff_max,
      "rollout_corr/seq_geo_ratio_max": seq_geo_ratio_max,
  }

  computed_is_weights: torch.Tensor | None = None
  if sampler_is == "token":
    w_is = (
        torch.clamp(token_ratio, max=sampler_is_threshold)
        if sampler_is_threshold is not None
        else token_ratio
    )
    computed_is_weights = (
        torch.where(valid_tok, w_is, zero).detach().to(torch.float32)
    )
    sa_token_metrics["rollout_corr/is_weight_mean"] = torch.sum(
        computed_is_weights * asst_mask_f
    )
    max_metrics["rollout_corr/is_weight_max"] = (
        torch.max(torch.where(asst_mask, computed_is_weights, zero))
        if has_elems
        else zero
    )
    clipped_mask = (
        ((token_ratio > sampler_is_threshold) & valid_tok)
        if sampler_is_threshold is not None
        else torch.zeros_like(asst_mask)
    )
    sa_token_metrics["rollout_corr/is_clipped_frac"] = torch.sum(
        clipped_mask.to(torch.float32)
    )

  sa_aux = _AuxMetricStats(
      valid_token_count=valid_token_count,
      valid_token_sums={
          "rollout_corr/logp_diff_mean": logp_diff_sum,
          "rollout_corr/mult_prob_error_mean": mult_prob_error_sum,
          "rollout_corr/prob_diff_mean": prob_diff_sum,
      },
      active_seq_count=active_seq_count,
      active_seq_sums={
          "rollout_corr/seq_kl_mean": torch.sum(seq_kl * active_seq_f),
          "rollout_corr/seq_geo_ratio_mean": torch.sum(
              seq_geo_ratio * active_seq_f
          ),
      },
      max_metrics=max_metrics,
      pearson_blocks={"rollout_corr/probs_pearson_corr": pearson_block},
  )

  return sa_token_metrics, sa_aux, computed_is_weights


def validate_supported_algo_options(
    algo_config: algorithm_config.AlgorithmConfig,
) -> None:
  """Fail-fast validation for algorithm options unsupported by TorchTitanEngine."""
  temp = (
      1.0 if algo_config.temperature is None else float(algo_config.temperature)
  )
  if not math.isfinite(temp) or temp <= 0:
    raise ValueError(
        "AlgorithmConfig.temperature must be finite and > 0, got"
        f" {algo_config.temperature!r}."
    )
  if algo_config.score_centering:
    raise ValueError(
        "TorchTitanEngine does not yet support score_centering=True."
    )
  if algo_config.sampler_is not in (None, "token"):
    raise ValueError(
        "TorchTitanEngine only supports sampler_is in (None, 'token'), got"
        f" {algo_config.sampler_is!r}."
    )
  if algo_config.sampler_is_threshold is not None:
    thresh = float(algo_config.sampler_is_threshold)
    if not math.isfinite(thresh) or thresh <= 0:
      raise ValueError(
          "AlgorithmConfig.sampler_is_threshold must be finite and > 0 if set,"
          f" got {algo_config.sampler_is_threshold!r}."
      )
  if (
      algo_config.sampler_rs is not None
      or algo_config.sampler_rs_min is not None
      or algo_config.sampler_rs_max is not None
  ):
    raise ValueError("TorchTitanEngine does not yet support sampler_rs.")
  if algo_config.seq_logprob_error_threshold is not None:
    raise ValueError(
        "TorchTitanEngine does not yet support seq_logprob_error_threshold."
    )


def _validate_supported_grpo_options(
    algo_config: algorithm_config.GRPOConfig,
) -> None:
  """Fail-fast validation for GRPO options unsupported by TorchTitanEngine."""
  validate_supported_algo_options(algo_config)
  if algo_config.epsilon_c is not None:
    raise ValueError(
        "TorchTitanEngine does not support epsilon_c constraint clipping."
    )


def _compute_grpo_loss_with_aux(
    per_token_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    old_per_token_logps: torch.Tensor | None,
    ref_per_token_logps: torch.Tensor | None,
    algo_config: algorithm_config.GRPOConfig,
    sampler_is_weights: torch.Tensor | None = None,
    sampler_agreement_applied: bool = False,
) -> tuple[algorithm_config.PolicyLossOutput[torch.Tensor], _AuxMetricStats]:
  """Computes unreduced GRPO loss, token-mean metrics, and auxiliary stats."""
  _validate_supported_grpo_options(algo_config)
  if per_token_logps.shape != completion_mask.shape:
    raise ValueError(
        f"per_token_logps shape {per_token_logps.shape} must match"
        f" completion_mask shape {completion_mask.shape}."
    )
  if (
      old_per_token_logps is not None
      and old_per_token_logps.shape != completion_mask.shape
  ):
    raise ValueError(
        f"old_per_token_logps shape {old_per_token_logps.shape} must match"
        f" completion_mask shape {completion_mask.shape}."
    )
  if (
      sampler_is_weights is not None
      and sampler_is_weights.shape != completion_mask.shape
  ):
    raise ValueError(
        f"sampler_is_weights shape {sampler_is_weights.shape} must match"
        f" completion_mask shape {completion_mask.shape}."
    )
  if (
      ref_per_token_logps is not None
      and ref_per_token_logps.shape != completion_mask.shape
  ):
    raise ValueError(
        f"ref_per_token_logps shape {ref_per_token_logps.shape} must match"
        f" completion_mask shape {completion_mask.shape}."
    )
  device = per_token_logps.device
  zero = torch.tensor(0.0, dtype=torch.float32, device=device)
  per_token_logps = per_token_logps.to(torch.float32)

  should_fuse = (
      algo_config.use_rollout_logps
      and old_per_token_logps is not None
      and sampler_is_weights is None
      and not sampler_agreement_applied
  )
  sa_token_metrics: dict[str, torch.Tensor] = {}
  sa_aux = _AuxMetricStats()
  if should_fuse:
    assert old_per_token_logps is not None
    sa_token_metrics, sa_aux, computed_is_weights = (
        _compute_sampler_agreement_torch(
            old_per_token_logps,
            per_token_logps,
            completion_mask,
            sampler_is=algo_config.sampler_is,
            sampler_is_threshold=algo_config.sampler_is_threshold,
        )
    )
    if computed_is_weights is not None:
      sampler_is_weights = computed_is_weights

  use_on_policy_old_logps = old_per_token_logps is None or (
      should_fuse and algo_config.sampler_is is not None
  )
  if use_on_policy_old_logps:
    effective_old_logps = per_token_logps.detach()
  else:
    assert old_per_token_logps is not None
    effective_old_logps = old_per_token_logps.to(torch.float32)

  active_mask = (
      (completion_mask > 0)
      & torch.isfinite(per_token_logps)
      & torch.isfinite(effective_old_logps)
  )

  safe_per_token_logps = torch.where(active_mask, per_token_logps, zero)
  safe_old_per_token_logps = torch.where(active_mask, effective_old_logps, zero)
  seq_importance_ratio = safe_per_token_logps - safe_old_per_token_logps

  token_denom = torch.sum(completion_mask.to(torch.float32))
  unreduced_ppo_kl = torch.sum(
      torch.where(active_mask, -seq_importance_ratio, zero)
  )

  seq_importance_ratio = torch.clamp(seq_importance_ratio, min=-20.0, max=20.0)

  if algo_config.loss_algo == "gspo-token":
    seq_mean_ratio = torch.sum(
        seq_importance_ratio, dim=-1, keepdim=True
    ) / torch.clamp(completion_mask.sum(dim=-1, keepdim=True), min=1.0)
    seq_importance_ratio = (
        safe_per_token_logps
        - safe_per_token_logps.detach()
        + seq_mean_ratio.detach()
    )
    seq_importance_ratio = torch.clamp(
        seq_importance_ratio, min=-10.0, max=10.0
    )

  is_ratio = torch.exp(seq_importance_ratio)

  raw_adv = (
      advantages if advantages.ndim == 2 else advantages.unsqueeze(1)
  ).to(torch.float32)
  adv = torch.where(active_mask & torch.isfinite(raw_adv), raw_adv, zero)

  epsilon_high = (
      algo_config.epsilon
      if algo_config.epsilon_high is None
      else algo_config.epsilon_high
  )
  pg_loss_1 = -adv * is_ratio
  pg_loss_2 = -adv * torch.clamp(
      is_ratio,
      min=1.0 - algo_config.epsilon,
      max=1.0 + epsilon_high,
  )

  per_token_loss = torch.maximum(pg_loss_1, pg_loss_2)

  unreduced_clip_frac = torch.sum(
      torch.where(active_mask, (pg_loss_2 > pg_loss_1).to(torch.float32), zero)
  )

  safe_sis: torch.Tensor | None = None
  if sampler_is_weights is not None:
    safe_sis = torch.where(
        active_mask & torch.isfinite(sampler_is_weights),
        sampler_is_weights.to(torch.float32),
        zero,
    ).detach()
    per_token_loss = per_token_loss * safe_sis

  # KL divergence
  unreduced_kl = torch.tensor(0.0, dtype=torch.float32, device=device)
  if ref_per_token_logps is not None and (
      algo_config.beta != 0.0 or algo_config.force_compute_kl
  ):
    kl = compute_kl_divergence(
        per_token_logps,
        ref_per_token_logps,
        method=algo_config.kl_loss_mode,
        clamp_value=algo_config.kl_clamp_value,
    )
    kl = torch.where(active_mask, kl, zero)
    unreduced_kl = torch.sum(kl)
    if algo_config.beta != 0.0:
      per_token_loss = per_token_loss + algo_config.beta * kl

  # Aggregation mode
  unreduced_loss, local_denom = aggregate_per_token_metric(
      per_token_loss,
      completion_mask,
      algo_config.loss_agg_mode,
      active_mask=active_mask,
  )

  if safe_sis is not None:
    weight_mean_sum = torch.sum(safe_sis)
    if safe_sis.numel() > 0:
      weight_min = torch.min(
          torch.where(
              active_mask,
              safe_sis,
              torch.tensor(float("inf"), dtype=torch.float32, device=device),
          )
      )
    else:
      weight_min = torch.tensor(
          float("inf"), dtype=torch.float32, device=device
      )
  else:
    weight_mean_sum = token_denom
    weight_min = torch.tensor(1.0, dtype=torch.float32, device=device)

  metric_sums: dict[str, torch.Tensor] = {
      "pg_clipfrac": unreduced_clip_frac,
      "ppo_kl": unreduced_ppo_kl,
      "kl": unreduced_kl,
      "rollout_corr/is_weight_mean": weight_mean_sum,
  }
  metric_sums.update(sa_token_metrics)

  loss_output = algorithm_config.PolicyLossOutput(
      loss_sum=unreduced_loss,
      denominator=local_denom,
      metrics=metric_sums,
      token_denom=token_denom,
  )
  aux_stats = dataclasses.replace(
      sa_aux,
      min_metrics={
          **sa_aux.min_metrics,
          "rollout_corr/is_weight_min": weight_min,
      },
  )
  return loss_output, aux_stats


def compute_grpo_loss(
    per_token_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    old_per_token_logps: torch.Tensor | None,
    ref_per_token_logps: torch.Tensor | None,
    algo_config: algorithm_config.GRPOConfig,
    sampler_is_weights: torch.Tensor | None = None,
    sampler_agreement_applied: bool = False,
) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
  """Computes unreduced GRPO loss sum and denominators without scalar unpacks.

  Matches `tunix.rl.algo.algo_core.grpo_loss_fn` and
  `tunix.rl.common.aggregate_loss`.

  Args:
    per_token_logps: [B, R] policy logps.
    completion_mask: [B, R] completion mask.
    advantages: [B] or [B, R] advantages.
    old_per_token_logps: [B, R] or None.
    ref_per_token_logps: [B, R] or None.
    algo_config: Algorithm GRPO configuration.
    sampler_is_weights: Optional precomputed [B, R] sampler IS weights.
    sampler_agreement_applied: Whether sampler agreement was already applied.

  Returns:
    PolicyLossOutput containing pure 0D scalar tensor metrics.
  """
  loss_output, _ = _compute_grpo_loss_with_aux(
      per_token_logps=per_token_logps,
      completion_mask=completion_mask,
      advantages=advantages,
      old_per_token_logps=old_per_token_logps,
      ref_per_token_logps=ref_per_token_logps,
      algo_config=algo_config,
      sampler_is_weights=sampler_is_weights,
      sampler_agreement_applied=sampler_agreement_applied,
  )
  return loss_output


class GRPOPolicyLoss:
  """Registered `'grpo'` policy loss plugin delegating to `compute_grpo_loss`."""

  def validate(
      self,
      algo_config: algorithm_config.AlgorithmConfig,
  ) -> None:
    """Validates `GRPOConfig` fields and options supported by TorchTitan."""
    if not isinstance(algo_config, algorithm_config.GRPOConfig):
      raise TypeError(
          "TorchTitan GRPOPolicyLoss requires GRPOConfig, got"
          f" {type(algo_config).__name__}."
      )
    known_fields = _LOSS_FIELDS_IMPLEMENTED | _FIELDS_IGNORED_BY_LOSS
    actual_fields = {f.name for f in dataclasses.fields(algo_config)}
    unknown_fields = sorted(actual_fields - known_fields)
    if unknown_fields:
      raise ValueError(
          "GRPOConfig contains unsupported fields not audited by"
          f" TorchTitanEngine: {unknown_fields}."
      )
    if algo_config.policy_loss_fn != "grpo":
      raise ValueError(
          "TorchTitanEngine only supports policy_loss_fn='grpo', got"
          f" {algo_config.policy_loss_fn!r}."
      )
    if algo_config.loss_algo not in ("grpo", "gspo-token"):
      raise ValueError(
          "TorchTitanEngine only supports loss_algo in ('grpo', 'gspo-token'),"
          f" got {algo_config.loss_algo!r}."
      )
    if algo_config.loss_agg_mode not in (
        "token-mean",
        "sequence-mean-token-mean",
    ):
      raise ValueError(
          "TorchTitanEngine only supports loss_agg_mode in ('token-mean',"
          f" 'sequence-mean-token-mean'), got {algo_config.loss_agg_mode!r}."
      )
    if algo_config.kl_loss_mode not in ("kl", "mse_kl", "low_var_kl"):
      raise ValueError(
          "TorchTitanEngine only supports kl_loss_mode in ('kl', 'mse_kl',"
          f" 'low_var_kl'), got {algo_config.kl_loss_mode!r}."
      )
    if algo_config.kl_clamp_value is not None:
      kl_clamp = float(algo_config.kl_clamp_value)
      if not math.isfinite(kl_clamp) or kl_clamp <= 0:
        raise ValueError(
            "GRPOConfig.kl_clamp_value must be finite and positive if set,"
            f" got {algo_config.kl_clamp_value!r}."
        )
    _validate_supported_grpo_options(algo_config)

  def _compute_with_aux(
      self,
      inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
      algo_config: algorithm_config.AlgorithmConfig,
  ) -> tuple[algorithm_config.PolicyLossOutput[torch.Tensor], _AuxMetricStats]:
    """Computes GRPO policy loss output together with auxiliary metric stats."""
    if not isinstance(algo_config, algorithm_config.GRPOConfig):
      raise TypeError(
          "GRPOPolicyLoss requires GRPOConfig, got"
          f" {type(algo_config).__name__}."
      )
    if inputs.segment_ids is not None:
      raise ValueError(
          "GRPOPolicyLoss does not support packed payloads (segment_ids must"
          " be None)."
      )
    return _compute_grpo_loss_with_aux(
        per_token_logps=inputs.per_token_logps,
        completion_mask=inputs.completion_mask,
        advantages=inputs.advantages,
        old_per_token_logps=inputs.old_per_token_logps,
        ref_per_token_logps=inputs.ref_per_token_logps,
        algo_config=algo_config,
        sampler_is_weights=inputs.sampler_is_weights,
        sampler_agreement_applied=inputs.sampler_agreement_applied,
    )

  def __call__(
      self,
      inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
      algo_config: algorithm_config.AlgorithmConfig,
  ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
    return self._compute_with_aux(inputs, algo_config)[0]


register_torch_policy_loss("grpo", GRPOPolicyLoss(), overwrite=True)
