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

"""Zero-ML-dependency per-token model FLOPs specification."""

from __future__ import annotations

import dataclasses
import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class ModelFlopsSpecLike(Protocol):
  """Structural contract for a 5-field per-token model FLOPs specification."""

  @property
  def fwd_bwd_tflops_per_token(self) -> float: ...

  @property
  def fwd_only_tflops_per_token(self) -> float: ...

  @property
  def attn_fwd_tflops_per_token_sq(self) -> float: ...

  @property
  def local_attn_fwd_tflops_per_token_sq(self) -> float: ...

  @property
  def sliding_window_size(self) -> int | None: ...


@runtime_checkable
class SupportsFlopsSpec(Protocol):
  """Structural contract for trainers/engines that expose a FLOPs spec."""

  def flops_spec(self) -> ModelFlopsSpecLike: ...


@dataclasses.dataclass(frozen=True, slots=True)
class ModelFlopsSpec:
  """Per-token FLOPs coefficients (in TFLOPs/token) for a trainer model.

  Linear weight FLOPs scale with non-pad `valid_tokens`. Global causal
  self-attention scales with `attn_fwd_tflops_per_token_sq * avg_seq_len`
  (`3x` for `fwd_bwd`), while local causal sliding-window layers of width `W`
  scale with `avg_seq_len` for `S <= W` (or uncapped) and `2*W - W^2/S` for
  `S > W` (`S*W - W^2/2` attended pairs).
  """

  fwd_bwd_tflops_per_token: float
  fwd_only_tflops_per_token: float
  attn_fwd_tflops_per_token_sq: float = 0.0
  local_attn_fwd_tflops_per_token_sq: float = 0.0
  sliding_window_size: int | None = None

  def __post_init__(self) -> None:
    for name in (
        "fwd_bwd_tflops_per_token",
        "fwd_only_tflops_per_token",
        "attn_fwd_tflops_per_token_sq",
        "local_attn_fwd_tflops_per_token_sq",
    ):
      val = getattr(self, name)
      if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    sw = self.sliding_window_size
    if sw is None:
      return
    if isinstance(sw, bool) or not isinstance(sw, int):
      raise TypeError(f"sliding_window_size must be int, got {sw!r}.")
    if sw <= 0:
      raise ValueError(f"sliding_window_size must be > 0, got {sw!r}.")

  @classmethod
  def from_like(cls, spec: ModelFlopsSpecLike) -> ModelFlopsSpec:
    """Returns a validated `ModelFlopsSpec` from a `ModelFlopsSpecLike`."""
    if isinstance(spec, cls):
      return spec
    return cls(
        fwd_bwd_tflops_per_token=spec.fwd_bwd_tflops_per_token,
        fwd_only_tflops_per_token=spec.fwd_only_tflops_per_token,
        attn_fwd_tflops_per_token_sq=spec.attn_fwd_tflops_per_token_sq,
        local_attn_fwd_tflops_per_token_sq=(
            spec.local_attn_fwd_tflops_per_token_sq
        ),
        sliding_window_size=spec.sliding_window_size,
    )

  def tflops_for_batch(
      self, *, valid_tokens: int, num_sequences: int, fwd_only: bool = False
  ) -> float:
    """Returns useful TFLOPs for a microbatch.

    Uses the batch mean sequence length (`valid_tokens / num_sequences`), which
    under-counts quadratic attention on mixed-length batches because attention
    scales with the sum of squared sequence lengths.

    Args:
      valid_tokens: Non-pad token count in the microbatch (`>= 0`).
      num_sequences: Number of sequences contributing to `valid_tokens` (`> 0`).
      fwd_only: Whether to compute forward-only FLOPs instead of fwd+bwd.
    """
    if isinstance(valid_tokens, bool) or not isinstance(valid_tokens, int):
      raise TypeError(f"valid_tokens must be int, got {valid_tokens!r}.")
    if valid_tokens < 0:
      raise ValueError(f"valid_tokens must be >= 0, got {valid_tokens!r}.")
    if isinstance(num_sequences, bool) or not isinstance(num_sequences, int):
      raise TypeError(f"num_sequences must be int, got {num_sequences!r}.")
    if num_sequences <= 0:
      raise ValueError(f"num_sequences must be > 0, got {num_sequences!r}.")
    if valid_tokens == 0:
      return 0.0
    linear = (
        self.fwd_only_tflops_per_token
        if fwd_only
        else self.fwd_bwd_tflops_per_token
    )
    avg_len = float(valid_tokens) / float(num_sequences)
    attn_fwd = self.attn_fwd_tflops_per_token_sq * avg_len
    if self.local_attn_fwd_tflops_per_token_sq > 0.0:
      w = self.sliding_window_size
      eff = (
          avg_len if w is None or avg_len <= w else 2.0 * w - (w * w) / avg_len
      )
      attn_fwd += self.local_attn_fwd_tflops_per_token_sq * eff
    return float(valid_tokens) * (
        linear + (1.0 if fwd_only else 3.0) * attn_fwd
    )
