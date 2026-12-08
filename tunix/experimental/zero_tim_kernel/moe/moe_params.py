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
"""Parameter container of the MoE block."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
from jax import lax


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MoeParams:
  """Router and (local) expert weights of one MoE layer.

  Weights may be `bfloat16` (inference) or `float32` master parameters
  (training): every forward and backward kernel casts weights to `bfloat16` on
  entry, and `moe_bwd` returns gradients in each leaf's input dtype.

  Attributes:
    w_router: `[D, E]` bf16/f32 router weight (all `E` experts; HF `mlp.gate`).
    w_gate: `[E_local, D, F]` bf16/f32 expert gate projections.
    w_up: `[E_local, D, F]` bf16/f32 expert up projections.
    w_down: `[E_local, F, D]` bf16/f32 expert down projections.

  Stacked over layers (`[L, D, E]`, `[L, E_local, D, F]`, ...) for
  `moe_block(..., layer=)`: the kernels select the layer inside.
  """

  # Leaves are arrays (or PartitionSpecs when used as a shard_map spec tree).
  w_router: Any
  w_gate: Any
  w_up: Any
  w_down: Any

  def as_tuple(self):
    return (self.w_router, self.w_gate, self.w_up, self.w_down)

  @property
  def num_experts(self) -> int:
    return int(self.w_router.shape[-1])

  @property
  def num_local_experts(self) -> int:
    return int(self.w_gate.shape[-3])

  @property
  def stacked(self) -> bool:
    """Whether the weights carry a leading layer axis."""
    return self.w_gate.ndim == 4

  def router_weight(self, layer: jax.Array | int | None = None) -> jax.Array:
    """The `[D, E]` router weight (layer `layer` of a stacked `[L, D, E]`)."""
    if layer is None:
      if self.stacked:
        raise ValueError('stacked MoE weights need layer=')
      return self.w_router
    if not self.stacked:
      raise ValueError('layer= needs stacked [L, ...] MoE weights')
    return lax.dynamic_index_in_dim(self.w_router, layer, 0, keepdims=False)
