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
"""Mixture-of-experts block of a Zero-TIM decoder layer (Qwen3-MoE).

The layer kernel runs the attention half (`Geom.moe`: input norm .. post
attention norm) and emits `(x_mid f32, h2 bf16)`; this package turns them into
the layer output with four row-independent steps, each a numerics-contract
item (see `architecture_playbooks.md`, MoE):

  router      `logits = h2 . W_r` (full-K f32 dot, Pallas), f32 softmax over
              the experts, top-k by value with the lowest index on ties,
              weights renormalised in f32 (`norm_topk_prob`).
  dispatch    rows sorted by expert (stable), every expert's rows padded to a
              tile multiple: data movement only.
  expert FFN  per row and expert `y = bf16(bf16(silu(g) * u) . Wd)` with
              `g = x . Wg`, `u = x . Wu` full-K f32 dots (Pallas, one program
              per expert, weights resident, rows streamed).
  combine     `s = ((w_0 y_0 + w_1 y_1) + ...)` in f32 in top-k rank order,
              `out = bf16(x_mid + s)` (Pallas): the same rounding point as the
              dense layer's `bf16(x_mid + down)`.

Every row's arithmetic is independent of the other rows (for finite live inputs;
masked rows may be non-finite because `dispatch.mask_h` zeroes them before the
kernels, while `moe_decode`'s MXU one-hot selector dot propagates live NaN/Inf
rather than silently zeroing them), of how the rows are grouped into tiles, and
of which rank computes it, so decode == prefill == training forward and EP /
batch composition do not change the bits.
"""
