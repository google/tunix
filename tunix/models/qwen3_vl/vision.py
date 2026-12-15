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

"""JAX/NNX vision tower for Qwen3-VL and Qwen3.5 multimodal models.

Faithfully mirrors HuggingFace `Qwen3VLVisionModel` (with DeepStack mergers)
and `Qwen3_5VisionModel` (without DeepStack mergers) as well as Miles's
`miles_plugins.models.qwen3_5.vision.Qwen3_5VisionTower`, with per-frame
batched self-attention so multi-frame videos (up to 448 frames in TimeLens) run
in O(F * L_f^2) memory on TPU instead of O((F * L_f)^2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import glob
import json
import math
import os
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as safe_flax
from tunix.utils import compat


@dataclasses.dataclass(frozen=True)
class Qwen3VisionConfig:
  """Configuration for the Qwen3-VL / Qwen3.5 ViT vision encoder."""

  depth: int = 24
  hidden_size: int = 1024
  num_heads: int = 16
  intermediate_size: int = 4096
  hidden_act: str = "gelu_pytorch_tanh"
  in_channels: int = 3
  patch_size: int = 16
  temporal_patch_size: int = 2
  spatial_merge_size: int = 2
  out_hidden_size: int = 2048
  num_position_embeddings: int = 2304
  deepstack_visual_indexes: tuple[int, ...] = ()
  dtype: Any = jnp.bfloat16
  param_dtype: Any = jnp.bfloat16

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @property
  def patch_dim(self) -> int:
    return (
        self.in_channels
        * self.temporal_patch_size
        * self.patch_size
        * self.patch_size
    )

  @property
  def num_grid_per_side(self) -> int:
    return int(round(math.sqrt(self.num_position_embeddings)))

  @classmethod
  def from_hf_dict(
      cls,
      vision_cfg: Mapping[str, Any],
      *,
      dtype: Any = jnp.bfloat16,
      param_dtype: Any = jnp.bfloat16,
  ) -> "Qwen3VisionConfig":
    """Builds a Qwen3VisionConfig from an HF `config.json['vision_config']`."""
    return cls(
        depth=int(vision_cfg["depth"]),
        hidden_size=int(vision_cfg["hidden_size"]),
        num_heads=int(vision_cfg["num_heads"]),
        intermediate_size=int(vision_cfg["intermediate_size"]),
        hidden_act=str(vision_cfg.get("hidden_act", "gelu_pytorch_tanh")),
        in_channels=int(vision_cfg.get("in_channels", 3)),
        patch_size=int(vision_cfg.get("patch_size", 16)),
        temporal_patch_size=int(vision_cfg.get("temporal_patch_size", 2)),
        spatial_merge_size=int(vision_cfg.get("spatial_merge_size", 2)),
        out_hidden_size=int(vision_cfg["out_hidden_size"]),
        num_position_embeddings=int(
            vision_cfg.get("num_position_embeddings", 2304)
        ),
        deepstack_visual_indexes=tuple(
            int(i) for i in (vision_cfg.get("deepstack_visual_indexes") or ())
        ),
        dtype=dtype,
        param_dtype=param_dtype,
    )

  @classmethod
  def qwen3_vl_2b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        intermediate_size=4096,
        out_hidden_size=2048,
        deepstack_visual_indexes=(5, 11, 17),
    )

  @classmethod
  def qwen3_vl_4b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        intermediate_size=4096,
        out_hidden_size=2560,
        deepstack_visual_indexes=(5, 11, 17),
    )

  @classmethod
  def qwen3_vl_8b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=4096,
        deepstack_visual_indexes=(8, 16, 24),
    )

  @classmethod
  def qwen3_vl_30b_a3b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=2048,
        deepstack_visual_indexes=(8, 16, 24),
    )

  @classmethod
  def qwen3p5_0p8b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=12,
        hidden_size=768,
        num_heads=12,
        intermediate_size=3072,
        out_hidden_size=1024,
    )

  @classmethod
  def qwen3p5_2b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        intermediate_size=4096,
        out_hidden_size=2048,
    )

  @classmethod
  def qwen3p5_4b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        intermediate_size=4096,
        out_hidden_size=2560,
    )

  @classmethod
  def qwen3p5_9b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=4096,
    )

  @classmethod
  def qwen3p5_27b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=5120,
    )

  @classmethod
  def qwen3p5_35b_a3b(cls) -> "Qwen3VisionConfig":
    return cls(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=2048,
    )


def _rotate_half(x: jax.Array) -> jax.Array:
  half = x.shape[-1] // 2
  return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rotary_pos_emb_vision(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Applies 2D vision RoPE in float32, matching HF `apply_rotary_pos_emb_vision`."""
  orig_dtype = q.dtype
  q_f = q.astype(jnp.float32)
  k_f = k.astype(jnp.float32)
  cos_f = cos[..., None, :].astype(jnp.float32)
  sin_f = sin[..., None, :].astype(jnp.float32)
  q_out = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
  k_out = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
  return q_out.astype(orig_dtype), k_out.astype(orig_dtype)


def _rot_pos_ids_np(h: int, w: int, merge: int) -> np.ndarray:
  """Returns `[h * w, 2]` `(row, col)` coordinates in spatial-merge block order."""
  rows = np.broadcast_to(np.arange(h, dtype=np.int32).reshape(h, 1), (h, w))
  cols = np.broadcast_to(np.arange(w, dtype=np.int32).reshape(1, w), (h, w))
  rows = rows.reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3)
  cols = cols.reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3)
  return np.stack([rows.reshape(-1), cols.reshape(-1)], axis=-1)


def build_vision_geometry(
    grid_thw: np.ndarray | Sequence[Sequence[int]],
    config: Qwen3VisionConfig,
) -> dict[str, Any]:
  """Precomputes bilinear pos-embed indices/weights, 2D RoPE cos/sin, and frame layout.

  Frames are packed into `[num_frames, max_frame_len]` so multi-frame videos
  execute self-attention independently per temporal frame in O(F * L_f^2).
  """
  grids = [tuple(int(v) for v in row) for row in np.asarray(grid_thw).tolist()]
  if not grids:
    raise ValueError("grid_thw must contain at least one (t, h, w) entry.")
  side = config.num_grid_per_side
  merge = config.spatial_merge_size
  rotary_dim = config.head_dim // 2

  b_idx_list: list[np.ndarray] = []
  b_w_list: list[np.ndarray] = []
  pos_list: list[np.ndarray] = []
  frame_lengths: list[int] = []

  max_grid = 1
  for t, h, w in grids:
    max_grid = max(max_grid, h, w)
    h_idxs = np.linspace(0.0, side - 1, h, dtype=np.float32)
    w_idxs = np.linspace(0.0, side - 1, w, dtype=np.float32)
    h_floor = np.floor(h_idxs).astype(np.int32)
    w_floor = np.floor(w_idxs).astype(np.int32)
    h_ceil = np.minimum(h_floor + 1, side - 1)
    w_ceil = np.minimum(w_floor + 1, side - 1)
    dh = h_idxs - h_floor
    dw = w_idxs - w_floor
    dh_g, dw_g = np.meshgrid(dh, dw, indexing="ij")
    hf_g, wf_g = np.meshgrid(h_floor, w_floor, indexing="ij")
    hc_g, wc_g = np.meshgrid(h_ceil, w_ceil, indexing="ij")
    w11 = dh_g * dw_g
    w10 = dh_g - w11
    w01 = dw_g - w11
    w00 = 1.0 - dh_g - w01

    idx_4 = np.stack([
        hf_g * side + wf_g,
        hf_g * side + wc_g,
        hc_g * side + wf_g,
        hc_g * side + wc_g,
    ], axis=0)  # [4, h, w]
    w_4 = np.stack([w00, w01, w10, w11], axis=0)  # [4, h, w]

    # Reorder into spatial-merge block order (h//m, w//m, m, m) -> (h*w,).
    idx_4 = (
        idx_4.reshape(4, h // merge, merge, w // merge, merge)
        .transpose(0, 1, 3, 2, 4)
        .reshape(4, h * w)
    )
    w_4 = (
        w_4.reshape(4, h // merge, merge, w // merge, merge)
        .transpose(0, 1, 3, 2, 4)
        .reshape(4, h * w)
    )
    rot_ids = _rot_pos_ids_np(h, w, merge)
    for _ in range(t):
      b_idx_list.append(idx_4)
      b_w_list.append(w_4)
      pos_list.append(rot_ids)
      frame_lengths.append(h * w)

  bilinear_indices = np.concatenate(b_idx_list, axis=1)  # [4, N]
  bilinear_weights = np.concatenate(b_w_list, axis=1)  # [4, N]
  positions = np.concatenate(pos_list, axis=0)  # [N, 2]

  inv_freq = 1.0 / (
      10000.0
      ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim))
  )
  freqs = np.outer(np.arange(max_grid, dtype=np.float32), inv_freq)
  rot_emb = freqs[positions].reshape(positions.shape[0], -1)  # [N, head_dim//2]
  emb = np.concatenate([rot_emb, rot_emb], axis=-1)  # [N, head_dim]
  cos = np.cos(emb).astype(np.float32)
  sin = np.sin(emb).astype(np.float32)

  return {
      "bilinear_indices": bilinear_indices,
      "bilinear_weights": bilinear_weights,
      "cos": cos,
      "sin": sin,
      "frame_lengths": frame_lengths,
  }


def _round_up_bucket(value: int, step: int) -> int:
  return max(step, ((value + step - 1) // step) * step)


class _PatchEmbed(nnx.Module):
  """Equivalent to `nn.Conv3d(C, D, kernel=(T, P, P), stride=(T, P, P))`."""

  def __init__(self, config: Qwen3VisionConfig, *, rngs: nnx.Rngs):
    self.config = config
    self.dtype = config.dtype
    self.proj = nnx.Linear(
        in_features=config.patch_dim,
        out_features=config.hidden_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def __call__(self, pixel_values: jax.Array) -> jax.Array:
    x = jnp.asarray(pixel_values, dtype=self.dtype)
    return self.proj(x)


class _VisionAttention(nnx.Module):
  """Multi-head bidirectional self-attention per padded frame `[F, L_f, D]`."""

  def __init__(self, config: Qwen3VisionConfig, *, rngs: nnx.Rngs):
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.scale = float(self.head_dim) ** -0.5
    self.dtype = config.dtype
    self.qkv = nnx.Linear(
        in_features=config.hidden_size,
        out_features=3 * config.hidden_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.proj = nnx.Linear(
        in_features=config.hidden_size,
        out_features=config.hidden_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def __call__(
      self,
      x: jax.Array,  # [F, L_f, D]
      cos: jax.Array,  # [F, L_f, head_dim]
      sin: jax.Array,  # [F, L_f, head_dim]
      frame_mask: jax.Array,  # [F, L_f] bool
  ) -> jax.Array:
    f_dim, l_dim, _ = x.shape
    qkv = self.qkv(x).reshape(f_dim, l_dim, 3, self.num_heads, self.head_dim)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)

    # Attention logits in float32 for numerical parity with HF/FA3.
    logits = jnp.einsum(
        "flhd,fkhd->fhlk",
        q.astype(jnp.float32) * self.scale,
        k.astype(jnp.float32),
    )
    key_mask = frame_mask[:, None, None, :]  # [F, 1, 1, L_f]
    logits = jnp.where(key_mask, logits, jnp.float32(-1e30))
    probs = jax.nn.softmax(logits, axis=-1).astype(self.dtype)
    probs = jnp.where(frame_mask[:, None, :, None], probs, jnp.zeros_like(probs))
    out = jnp.einsum("fhlk,fkhd->flhd", probs, v)
    out = out.reshape(f_dim, l_dim, self.num_heads * self.head_dim)
    return self.proj(out)


class _VisionMLP(nnx.Module):
  """ViT feed-forward network matching `Qwen3VLVisionMLP`."""

  def __init__(self, config: Qwen3VisionConfig, *, rngs: nnx.Rngs):
    self.approximate_gelu = config.hidden_act == "gelu_pytorch_tanh"
    self.linear_fc1 = nnx.Linear(
        in_features=config.hidden_size,
        out_features=config.intermediate_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.linear_fc2 = nnx.Linear(
        in_features=config.intermediate_size,
        out_features=config.hidden_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    h = self.linear_fc1(x)
    h = jax.nn.gelu(h, approximate=self.approximate_gelu)
    return self.linear_fc2(h)


class _VisionBlock(nnx.Module):
  """Single ViT encoder block."""

  def __init__(self, config: Qwen3VisionConfig, *, rngs: nnx.Rngs):
    self.norm1 = nnx.LayerNorm(
        num_features=config.hidden_size,
        epsilon=1e-6,
        rngs=rngs,
        dtype=jnp.float32,
        param_dtype=config.param_dtype,
    )
    self.norm2 = nnx.LayerNorm(
        num_features=config.hidden_size,
        epsilon=1e-6,
        rngs=rngs,
        dtype=jnp.float32,
        param_dtype=config.param_dtype,
    )
    self.attn = _VisionAttention(config, rngs=rngs)
    self.mlp = _VisionMLP(config, rngs=rngs)
    self.dtype = config.dtype

  def __call__(
      self,
      x: jax.Array,
      cos: jax.Array,
      sin: jax.Array,
      frame_mask: jax.Array,
  ) -> jax.Array:
    h = self.norm1(x.astype(jnp.float32)).astype(self.dtype)
    x = x + self.attn(h, cos, sin, frame_mask)
    h = self.norm2(x.astype(jnp.float32)).astype(self.dtype)
    x = x + self.mlp(h)
    return x


class _PatchMerger(nnx.Module):
  """Spatial 2x2 patch merger matching `Qwen3VLVisionPatchMerger`."""

  def __init__(
      self,
      config: Qwen3VisionConfig,
      *,
      use_postshuffle_norm: bool = False,
      rngs: nnx.Rngs,
  ):
    self.hidden_size = config.hidden_size
    self.merge_unit = config.spatial_merge_size**2
    self.merged_size = config.hidden_size * self.merge_unit
    self.use_postshuffle_norm = use_postshuffle_norm
    self.dtype = config.dtype
    norm_dim = self.merged_size if use_postshuffle_norm else config.hidden_size
    self.norm = nnx.LayerNorm(
        num_features=norm_dim,
        epsilon=1e-6,
        rngs=rngs,
        dtype=jnp.float32,
        param_dtype=config.param_dtype,
    )
    self.linear_fc1 = nnx.Linear(
        in_features=self.merged_size,
        out_features=self.merged_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.linear_fc2 = nnx.Linear(
        in_features=self.merged_size,
        out_features=config.out_hidden_size,
        use_bias=True,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    # x: [..., N_patches, hidden_size] with N_patches divisible by merge_unit.
    if self.use_postshuffle_norm:
      x = x.reshape(-1, self.merged_size)
      x = self.norm(x.astype(jnp.float32)).astype(self.dtype)
    else:
      x = self.norm(x.astype(jnp.float32)).astype(self.dtype)
      x = x.reshape(-1, self.merged_size)
    # HF Qwen3VLVisionPatchMerger uses exact nn.GELU() (approximate=False).
    h = jax.nn.gelu(self.linear_fc1(x), approximate=False)
    return self.linear_fc2(h)


class Qwen3VisionTower(nnx.Module):
  """JAX/NNX port of HF `Qwen3VLVisionModel` and `Qwen3_5VisionModel`."""

  def __init__(self, config: Qwen3VisionConfig, *, rngs: nnx.Rngs):
    self.config = config
    self.patch_embed = _PatchEmbed(config, rngs=rngs)
    self.pos_embed = nnx.Param(
        nnx.initializers.zeros_init()(
            rngs.params(),
            (config.num_position_embeddings, config.hidden_size),
            config.param_dtype,
        )
    )
    self.blocks = compat.ModuleList(
        [_VisionBlock(config, rngs=rngs) for _ in range(config.depth)]
    )
    self.merger = _PatchMerger(
        config, use_postshuffle_norm=False, rngs=rngs
    )
    self.deepstack_visual_indexes = tuple(config.deepstack_visual_indexes)
    self.deepstack_merger_list = compat.ModuleList([
        _PatchMerger(config, use_postshuffle_norm=True, rngs=rngs)
        for _ in self.deepstack_visual_indexes
    ])

  def forward_frames(
      self,
      frame_patches: jax.Array,  # [F, L_f, patch_dim]
      bilinear_indices: jax.Array,  # [4, F, L_f] int32
      bilinear_weights: jax.Array,  # [4, F, L_f] float32
      cos: jax.Array,  # [F, L_f, head_dim] float32
      sin: jax.Array,  # [F, L_f, head_dim] float32
      frame_mask: jax.Array,  # [F, L_f] bool
  ) -> tuple[jax.Array, list[jax.Array]]:
    """JIT-friendly forward pass over padded frames `[F, L_f, patch_dim]`.

    Returns:
      merged: `[F, L_f // merge^2, out_hidden_size]`
      deepstack: list of K arrays each `[F, L_f // merge^2, out_hidden_size]`
    """
    f_dim, l_dim, _ = frame_patches.shape
    merge_unit = self.config.spatial_merge_size**2
    out_l = l_dim // merge_unit

    x = self.patch_embed(frame_patches)
    pos_table = self.pos_embed[...]
    gathered = pos_table[bilinear_indices]  # [4, F, L_f, hidden]
    pos = jnp.sum(
        gathered.astype(jnp.float32)
        * bilinear_weights[..., None].astype(jnp.float32),
        axis=0,
    ).astype(x.dtype)
    x = x + pos
    x = jnp.where(frame_mask[..., None], x, jnp.zeros_like(x))

    ds_index_map = {
        layer_idx: ds_i
        for ds_i, layer_idx in enumerate(self.deepstack_visual_indexes)
    }
    deepstack_outputs: list[jax.Array] = []
    for layer_idx, blk in enumerate(self.blocks):
      x = blk(x, cos, sin, frame_mask)
      if layer_idx in ds_index_map:
        ds_feat = self.deepstack_merger_list[ds_index_map[layer_idx]](x)
        deepstack_outputs.append(
            ds_feat.reshape(f_dim, out_l, self.config.out_hidden_size)
        )

    merged = self.merger(x).reshape(f_dim, out_l, self.config.out_hidden_size)
    return merged, deepstack_outputs

  def encode_patches(
      self,
      pixel_values: np.ndarray | jax.Array,
      grid_thw: np.ndarray | Sequence[Sequence[int]],
      *,
      length_bucket_step: int = 64,
      frame_bucket_step: int = 1,
      jit_fn: Any = None,
  ) -> tuple[np.ndarray, list[np.ndarray]]:
    """Encodes variable-resolution images/videos into flat visual tokens.

    Args:
      pixel_values: `[total_patches, patch_dim]` array from Qwen processor.
      grid_thw: `[num_media, 3]` `(t, h, w)` patch grid dimensions.
      length_bucket_step: Multiple of `spatial_merge_size**2` for padding
        per-frame patch lengths to avoid XLA recompilation.
      frame_bucket_step: Frame-count bucketing granularity.
      jit_fn: Optional pre-jitted `(state, frame_patches, b_idx, b_w, cos, sin,
        mask) -> (merged, deepstack)` callable.

    Returns:
      `(visual_embeds, deepstack_list)` where `visual_embeds` has shape
      `[total_merged_tokens, out_hidden_size]` and each entry in
      `deepstack_list` has the same shape.
    """
    pv = np.asarray(pixel_values, dtype=np.float32)
    geom = build_vision_geometry(grid_thw, self.config)
    frame_lengths: list[int] = geom["frame_lengths"]
    merge_unit = self.config.spatial_merge_size**2
    step = max(merge_unit, _round_up_bucket(length_bucket_step, merge_unit))
    num_frames = len(frame_lengths)
    max_len = max(frame_lengths)
    padded_f = _round_up_bucket(num_frames, max(1, frame_bucket_step))
    padded_l = _round_up_bucket(max_len, step)

    frame_patches = np.zeros(
        (padded_f, padded_l, self.config.patch_dim), dtype=np.float32
    )
    b_idx = np.zeros((4, padded_f, padded_l), dtype=np.int32)
    b_w = np.zeros((4, padded_f, padded_l), dtype=np.float32)
    cos = np.ones((padded_f, padded_l, self.config.head_dim), dtype=np.float32)
    sin = np.zeros((padded_f, padded_l, self.config.head_dim), dtype=np.float32)
    mask = np.zeros((padded_f, padded_l), dtype=bool)

    offset = 0
    for f_i, flen in enumerate(frame_lengths):
      frame_patches[f_i, :flen] = pv[offset : offset + flen]
      b_idx[:, f_i, :flen] = geom["bilinear_indices"][:, offset : offset + flen]
      b_w[:, f_i, :flen] = geom["bilinear_weights"][:, offset : offset + flen]
      cos[f_i, :flen] = geom["cos"][offset : offset + flen]
      sin[f_i, :flen] = geom["sin"][offset : offset + flen]
      mask[f_i, :flen] = True
      offset += flen

    if jit_fn is not None:
      merged_f, ds_f = jit_fn(
          jnp.asarray(frame_patches),
          jnp.asarray(b_idx),
          jnp.asarray(b_w),
          jnp.asarray(cos),
          jnp.asarray(sin),
          jnp.asarray(mask),
      )
    else:
      merged_f, ds_f = self.forward_frames(
          jnp.asarray(frame_patches),
          jnp.asarray(b_idx),
          jnp.asarray(b_w),
          jnp.asarray(cos),
          jnp.asarray(sin),
          jnp.asarray(mask),
      )

    merged_np = np.asarray(jax.device_get(merged_f))
    ds_np_list = [np.asarray(jax.device_get(d)) for d in ds_f]

    out_chunks = [
        merged_np[f_i, : flen // merge_unit]
        for f_i, flen in enumerate(frame_lengths)
    ]
    merged_flat = np.concatenate(out_chunks, axis=0)
    ds_flat = [
        np.concatenate(
            [
                ds_arr[f_i, : flen // merge_unit]
                for f_i, flen in enumerate(frame_lengths)
            ],
            axis=0,
        )
        for ds_arr in ds_np_list
    ]
    return merged_flat, ds_flat


def _iter_visual_safetensors(file_dir: str) -> dict[str, np.ndarray]:
  """Reads only `model.visual.*` tensors as host NumPy arrays.

  Returns plain host `np.ndarray` values (not local CPU PjRt `jax.Array`s) so
  downstream `reshape`/`.T`/`jax.device_put` work on both MCJAX and Pathways
  (`JAX_PLATFORMS=proxy,cpu`), where cross-client PjRt->proxy copies fail.
  """
  index_path = os.path.join(file_dir, "model.safetensors.index.json")
  tensors: dict[str, np.ndarray] = {}
  # Use framework="flax" so BF16 safetensors decode cleanly, then materialize
  # to host NumPy float32 to detach from the local CPU PjRt client.
  cpu_dev = jax.devices("cpu")[0]
  if os.path.isfile(index_path):
    weight_map = json.loads(open(index_path, encoding="utf-8").read())[
        "weight_map"
    ]
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
      if key.startswith("model.visual.") or key.startswith("visual."):
        shard_to_keys.setdefault(shard, []).append(key)
    for shard, keys in shard_to_keys.items():
      with jax.default_device(cpu_dev):
        with safe_flax.safe_open(
            os.path.join(file_dir, shard), framework="flax"
        ) as sf:
          for key in keys:
            tensors[key] = np.asarray(sf.get_tensor(key), dtype=np.float32)
  else:
    files = sorted(glob.glob(os.path.join(file_dir, "*.safetensors")))
    if not files:
      raise FileNotFoundError(f"No .safetensors files found in {file_dir}")
    for path in files:
      with jax.default_device(cpu_dev):
        with safe_flax.safe_open(path, framework="flax") as sf:
          for key in sf.keys():
            if key.startswith("model.visual.") or key.startswith("visual."):
              tensors[key] = np.asarray(sf.get_tensor(key), dtype=np.float32)
  return tensors


def load_vision_tower_from_safetensors(
    file_dir: str,
    config: Qwen3VisionConfig | None = None,
    *,
    mesh: jax.sharding.Mesh | None = None,
    dtype: Any = jnp.bfloat16,
    param_dtype: Any | None = None,
) -> Qwen3VisionTower:
  """Loads a `Qwen3VisionTower` directly from an HF Qwen3-VL / Qwen3.5 dir."""
  p_dtype = dtype if param_dtype is None else param_dtype
  if config is None:
    cfg_path = os.path.join(file_dir, "config.json")
    raw = json.loads(open(cfg_path, encoding="utf-8").read())
    if "vision_config" not in raw:
      raise ValueError(f"{cfg_path} does not contain 'vision_config'.")
    config = Qwen3VisionConfig.from_hf_dict(
        raw["vision_config"], dtype=dtype, param_dtype=p_dtype
    )

  tower = Qwen3VisionTower(config, rngs=nnx.Rngs(0))
  raw_tensors = _iter_visual_safetensors(file_dir)
  if not raw_tensors:
    raise ValueError(f"No `model.visual.*` tensors found in {file_dir}.")

  replicated = (
      jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      if mesh is not None
      else None
  )

  def _get(suffix: str) -> np.ndarray:
    for prefix in ("model.visual.", "visual."):
      k = prefix + suffix
      if k in raw_tensors:
        return raw_tensors[k]
    raise KeyError(f"Missing visual tensor {suffix!r} in {file_dir}")

  def _arr(x: jax.Array | np.ndarray) -> jax.Array:
    host = np.asarray(x, dtype=jnp.dtype(p_dtype))
    if replicated is not None:
      return jax.device_put(host, replicated)
    return jnp.asarray(host)

  def _load_linear(mod: nnx.Linear, prefix: str) -> None:
    w = _get(f"{prefix}.weight")
    b = _get(f"{prefix}.bias")
    mod.kernel.value = _arr(w.T)
    assert mod.bias is not None
    mod.bias.value = _arr(b)

  def _load_ln(mod: nnx.LayerNorm, prefix: str) -> None:
    assert mod.scale is not None and mod.bias is not None
    mod.scale.value = _arr(_get(f"{prefix}.weight"))
    mod.bias.value = _arr(_get(f"{prefix}.bias"))

  # Patch embedding: HF Conv3d weight is [hidden, C, T, P, P].
  pe_w = _get("patch_embed.proj.weight").reshape(config.hidden_size, -1).T
  tower.patch_embed.proj.kernel.value = _arr(pe_w)
  assert tower.patch_embed.proj.bias is not None
  tower.patch_embed.proj.bias.value = _arr(_get("patch_embed.proj.bias"))
  tower.pos_embed.value = _arr(_get("pos_embed.weight"))

  for i, blk in enumerate(tower.blocks):
    bp = f"blocks.{i}"
    _load_ln(blk.norm1, f"{bp}.norm1")
    _load_ln(blk.norm2, f"{bp}.norm2")
    _load_linear(blk.attn.qkv, f"{bp}.attn.qkv")
    _load_linear(blk.attn.proj, f"{bp}.attn.proj")
    _load_linear(blk.mlp.linear_fc1, f"{bp}.mlp.linear_fc1")
    _load_linear(blk.mlp.linear_fc2, f"{bp}.mlp.linear_fc2")

  def _load_merger(merger: _PatchMerger, prefix: str) -> None:
    _load_ln(merger.norm, f"{prefix}.norm")
    _load_linear(merger.linear_fc1, f"{prefix}.linear_fc1")
    _load_linear(merger.linear_fc2, f"{prefix}.linear_fc2")

  _load_merger(tower.merger, "merger")
  for ds_i, merger in enumerate(tower.deepstack_merger_list):
    _load_merger(merger, f"deepstack_merger_list.{ds_i}")

  return tower
