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

"""3D interleaved mRoPE, video/image patchification, and feature caching for Qwen3-VL / Qwen3.5."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import hashlib
import itertools
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image


def apply_interleaved_mrope(
    inputs: jax.Array,  # [B, L, N, rotary_dim]
    positions: jax.Array,  # [B, L] or [B, 3, L]
    *,
    head_dim: int,
    rope_theta: float = 5_000_000.0,
    mrope_section: Sequence[int] | None = None,
) -> jax.Array:
  """Applies standard 1D RoPE (`positions` 2D) or interleaved 3D mRoPE (`[B, 3, L]`).

  Matches HuggingFace `Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope` and
  `Qwen3_5TextRotaryEmbedding.apply_interleaved_mrope` bit-for-bit:
    - Qwen3-VL: `mrope_section=(24, 20, 20)`, `head_dim=128`, `rope_theta=5e6`
    - Qwen3.5:  `mrope_section=(11, 11, 10)`, `rotary_dim=64`, `rope_theta=1e7`
  """
  fraction = 2 * jnp.arange(0, head_dim // 2, dtype=jnp.float32) / head_dim
  timescale = jnp.float32(rope_theta) ** fraction

  if positions.ndim == 2:
    sinusoid_inp = (
        positions.astype(jnp.float32)[..., jnp.newaxis]
        / timescale[jnp.newaxis, jnp.newaxis, :]
    )
  elif positions.ndim == 3:
    if positions.shape[1] != 3:
      raise ValueError(
          f"Expected 3D mRoPE positions [B, 3, L], got {positions.shape}."
      )
    # freqs: [B, 3, L, head_dim // 2]
    freqs = (
        positions.astype(jnp.float32)[..., jnp.newaxis]
        / timescale[jnp.newaxis, jnp.newaxis, jnp.newaxis, :]
    )
    if mrope_section is None:
      sinusoid_inp = freqs[:, 0]
    else:
      sec = tuple(int(s) for s in mrope_section)
      if len(sec) != 3 or sum(sec) != head_dim // 2:
        raise ValueError(
            f"mrope_section {sec} must have 3 ints summing to {head_dim // 2}."
        )
      freqs_t = freqs[:, 0]
      for dim, offset in ((1, 1), (2, 2)):
        length = sec[dim] * 3
        freqs_t = freqs_t.at[..., offset:length:3].set(
            freqs[:, dim, ..., offset:length:3]
        )
      sinusoid_inp = freqs_t
  else:
    raise ValueError(f"Unsupported positions ndim={positions.ndim}")

  sinusoid_inp = sinusoid_inp[..., jnp.newaxis, :]
  sin = jnp.sin(sinusoid_inp).astype(inputs.dtype)
  cos = jnp.cos(sinusoid_inp).astype(inputs.dtype)

  first_half, second_half = jnp.split(inputs, 2, axis=-1)
  first_part = first_half * cos - second_half * sin
  second_part = second_half * cos + first_half * sin
  return jnp.concatenate([first_part, second_part], axis=-1).astype(
      inputs.dtype
  )


def scatter_visual_embeddings(
    text_embeddings: jax.Array,  # [B, L, D]
    visual_embeddings: jax.Array,  # [B, V, D]
    visual_mask: jax.Array,  # [B, L] bool
) -> jax.Array:
  """Replaces `visual_mask` tokens in `text_embeddings` with `visual_embeddings`.

  Uses a sentinel row at index `L` for unused padded slots so position 0 is
  never touched and text-only rows in mixed batches remain exact.
  """

  def _one(txt: jax.Array, vis: jax.Array, msk: jax.Array) -> jax.Array:
    seq_len = txt.shape[0]
    v_len = vis.shape[0]
    sentinel = jnp.zeros((1, txt.shape[1]), dtype=txt.dtype)
    padded = jnp.concatenate([txt, sentinel], axis=0)
    idx = jnp.nonzero(msk, size=v_len, fill_value=seq_len)[0]
    padded = padded.at[idx, :].set(jnp.asarray(vis, dtype=txt.dtype))
    return padded[:seq_len]

  return jax.vmap(_one)(text_embeddings, visual_embeddings, visual_mask)


def add_deepstack_embeddings(
    hidden_states: jax.Array,  # [B, L, D]
    deepstack_embeds: jax.Array,  # [B, V, D]
    visual_mask: jax.Array,  # [B, L] bool
) -> jax.Array:
  """Adds Qwen3-VL DeepStack visual features at `visual_mask` positions."""

  def _one(h: jax.Array, ds: jax.Array, msk: jax.Array) -> jax.Array:
    seq_len = h.shape[0]
    v_len = ds.shape[0]
    sentinel = jnp.zeros((1, h.shape[1]), dtype=h.dtype)
    padded = jnp.concatenate([h, sentinel], axis=0)
    idx = jnp.nonzero(msk, size=v_len, fill_value=seq_len)[0]
    padded = padded.at[idx, :].add(jnp.asarray(ds, dtype=h.dtype))
    return padded[:seq_len]

  return jax.vmap(_one)(hidden_states, deepstack_embeds, visual_mask)


def _vision_position_ids_single(
    start_position: int,
    grid_thw: Sequence[int],
    spatial_merge_size: int = 2,
) -> np.ndarray:
  """Matches HF `Qwen3VLModel.get_vision_position_ids` -> `[3, T*H_m*W_m]`."""
  llm_t = int(grid_thw[0])
  llm_h = int(grid_thw[1]) // spatial_merge_size
  llm_w = int(grid_thw[2]) // spatial_merge_size
  pos_t = np.repeat(np.arange(llm_t, dtype=np.int32), llm_h * llm_w)
  pos_h = np.tile(np.repeat(np.arange(llm_h, dtype=np.int32), llm_w), llm_t)
  pos_w = np.tile(np.arange(llm_w, dtype=np.int32), llm_h * llm_t)
  return np.stack(
      [pos_t + start_position, pos_h + start_position, pos_w + start_position],
      axis=0,
  )


def compute_mrope_positions(
    input_ids: np.ndarray,  # [L] or [B, L]
    image_grid_thw: np.ndarray | Sequence[Sequence[int]] | None = None,
    video_grid_thw: np.ndarray | Sequence[Sequence[int]] | None = None,
    *,
    image_token_id: int = 151655,
    video_token_id: int = 151656,
    spatial_merge_size: int = 2,
    attention_mask: np.ndarray | None = None,
    segment_ids: np.ndarray | None = None,
) -> np.ndarray:
  """Computes 3D mRoPE positions matching HF Qwen3-VL / Qwen3.5 `get_rope_index`.

  Also supports sequence-packed rows via `segment_ids` (`0` = pad, `1..S` =
  distinct packed trajectories), restarting `current_pos = 0` at every segment
  boundary exactly like Miles's `miles_plugins.models.qwen3_vl` THD patch.

  Args:
    input_ids: `[L]` or `[B, L]` int32 token IDs.
    image_grid_thw: `[N_img, 3]` `(t, h, w)` across the batch/sequence in order.
    video_grid_thw: `[N_vid, 3]` `(t, h, w)` across the batch/sequence in order.
      Multi-frame video grids are split per frame (`t=1`) because Qwen3-VL /
      Qwen3.5 interleave timestamps between video frames.
    image_token_id: Image pad placeholder token ID (`151655` Qwen3-VL, `248056`
      Qwen3.5).
    video_token_id: Video pad placeholder token ID (`151656` Qwen3-VL, `248057`
      Qwen3.5).
    spatial_merge_size: Spatial merge factor (default `2`).
    attention_mask: Optional boolean/int mask matching `input_ids` (`1` = valid).
    segment_ids: Optional packed segment IDs matching `input_ids` (`0` = pad,
      positive integers = distinct packed segments).

  Returns:
    `[3, L]` (if 1D input) or `[B, 3, L]` (if 2D input) int32 mRoPE positions.
  """
  ids_arr = np.asarray(input_ids, dtype=np.int32)
  squeeze_batch = ids_arr.ndim == 1
  if squeeze_batch:
    ids_2d = ids_arr[None, :]
    mask_2d = (
        None
        if attention_mask is None
        else np.asarray(attention_mask, dtype=bool)[None, :]
    )
    seg_2d = (
        None
        if segment_ids is None
        else np.asarray(segment_ids, dtype=np.int32)[None, :]
    )
  else:
    ids_2d = ids_arr
    mask_2d = (
        None
        if attention_mask is None
        else np.asarray(attention_mask, dtype=bool)
    )
    seg_2d = (
        None
        if segment_ids is None
        else np.asarray(segment_ids, dtype=np.int32)
    )

  img_grids: list[tuple[int, int, int]] = []
  if image_grid_thw is not None and len(image_grid_thw) > 0:
    for row in np.asarray(image_grid_thw, dtype=np.int32).reshape(-1, 3):
      img_grids.append((int(row[0]), int(row[1]), int(row[2])))

  vid_grids: list[tuple[int, int, int]] = []
  if video_grid_thw is not None and len(video_grid_thw) > 0:
    for row in np.asarray(video_grid_thw, dtype=np.int32).reshape(-1, 3):
      # Split temporal dim T into T per-frame grids (1, H, W), matching HF.
      for _ in range(int(row[0])):
        vid_grids.append((1, int(row[1]), int(row[2])))

  img_iter = iter(img_grids)
  vid_iter = iter(vid_grids)

  batch_size, seq_len = ids_2d.shape
  out = np.zeros((batch_size, 3, seq_len), dtype=np.int32)

  def _fill_segment(tokens: np.ndarray) -> np.ndarray:
    token_types = np.zeros(len(tokens), dtype=np.int32)
    token_types[tokens == image_token_id] = 1
    token_types[tokens == video_token_id] = 2
    current_pos = 0
    chunks: list[np.ndarray] = []
    for mod_type, group in itertools.groupby(
        enumerate(token_types.tolist()), key=lambda x: x[1]
    ):
      group_list = list(group)
      seg_len = len(group_list)
      if mod_type == 0:
        ar = np.arange(seg_len, dtype=np.int32) + current_pos
        chunks.append(np.stack([ar, ar, ar], axis=0))
        current_pos += seg_len
      else:
        grid = next(img_iter if mod_type == 1 else vid_iter)
        vis_pos = _vision_position_ids_single(
            current_pos, grid, spatial_merge_size=spatial_merge_size
        )
        if vis_pos.shape[1] != seg_len:
          raise ValueError(
              f"Modality {mod_type} token run length {seg_len} does not match"
              f" grid {grid} merged tokens {vis_pos.shape[1]}."
          )
        chunks.append(vis_pos)
        current_pos += max(grid[1], grid[2]) // spatial_merge_size
    if not chunks:
      return np.zeros((3, 0), dtype=np.int32)
    return np.concatenate(chunks, axis=1)

  for b in range(batch_size):
    if seg_2d is not None:
      row_seg = seg_2d[b]
      # Preserve order of appearance of positive segment IDs.
      seen: list[int] = []
      seen_set: set[int] = set()
      for sid in row_seg.tolist():
        if sid > 0 and sid not in seen_set:
          seen.append(sid)
          seen_set.add(sid)
      for sid in seen:
        idx = np.where(row_seg == sid)[0]
        out[b][:, idx] = _fill_segment(ids_2d[b, idx])
    elif mask_2d is not None:
      valid = mask_2d[b]
      if np.any(valid):
        out[b][:, valid] = _fill_segment(ids_2d[b, valid])
    else:
      out[b] = _fill_segment(ids_2d[b])

  return out[0] if squeeze_batch else out


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 56 * 56,
    max_pixels: int = 1280 * 28 * 28,
) -> tuple[int, int]:
  """Qwen3-VL / Qwen3.5 smart resize keeping aspect ratio and `factor` alignment."""
  h_bar = max(factor, round(height / factor) * factor)
  w_bar = max(factor, round(width / factor) * factor)
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / float(max_pixels))
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(float(min_pixels) / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return int(h_bar), int(w_bar)


def decode_video_frames_timelens(
    video_path: str | Path,
    *,
    fps: float = 2.0,
    max_frames: int = 448,
    min_pixels: int = 65536,
    total_pixels: int = 14680064,
    factor: int = 32,
    temporal_patch_size: int = 2,
) -> tuple[list[Image.Image], list[float]]:
  """Decodes a video matching Miles TimeLens sampling (`2 fps`, up to `448` frames).

  Uses PyAV (`av`) when available and transparently falls back to OpenCV (`cv2`),
  which is preinstalled on Trellis images. Frames are dynamically resized within
  `[min_pixels, total_pixels // num_frames]` aligned to `factor=32`.
  """
  path = str(video_path)
  frames_rgb: list[np.ndarray] = []
  timestamps: list[float] = []

  try:
    import av  # pylint: disable=g-import-not-at-top

    with av.open(path) as container:
      stream = container.streams.video[0]
      src_fps = float(stream.average_rate or 25.0)
      total_frames = int(stream.frames or 0)
      if total_frames <= 0:
        all_frames = [
            (f.to_ndarray(format="rgb24"), float(f.time or idx / src_fps))
            for idx, f in enumerate(container.decode(video=0))
        ]
        total_frames = len(all_frames)
        duration = (
            all_frames[-1][1]
            if all_frames and all_frames[-1][1] > 0
            else total_frames / max(src_fps, 1e-3)
        )
        n_target = min(max_frames, max(temporal_patch_size, int(round(duration * fps))))
        if n_target % temporal_patch_size != 0:
          n_target = max(temporal_patch_size, n_target - (n_target % temporal_patch_size))
        idxs = np.linspace(0, max(total_frames - 1, 0), n_target).round().astype(int)
        for i in idxs:
          frames_rgb.append(all_frames[int(i)][0])
          timestamps.append(round(all_frames[int(i)][1], 2))
      else:
        duration = total_frames / max(src_fps, 1e-3)
        n_target = min(max_frames, max(temporal_patch_size, int(round(duration * fps))))
        if n_target % temporal_patch_size != 0:
          n_target = max(temporal_patch_size, n_target - (n_target % temporal_patch_size))
        want = set(np.linspace(0, max(total_frames - 1, 0), n_target).round().astype(int).tolist())
        for idx, frame in enumerate(container.decode(video=0)):
          if idx in want:
            frames_rgb.append(frame.to_ndarray(format="rgb24"))
            ts = float(frame.time) if frame.time is not None else idx / max(src_fps, 1e-3)
            timestamps.append(round(ts, 2))
  except ImportError:
    import cv2  # pylint: disable=g-import-not-at-top

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
      raise FileNotFoundError(f"Could not open video with cv2: {path}")
    try:
      src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
      if src_fps <= 0:
        src_fps = 25.0
      total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
      if total_frames > 0:
        duration = total_frames / src_fps
        n_target = min(max_frames, max(temporal_patch_size, int(round(duration * fps))))
        if n_target % temporal_patch_size != 0:
          n_target = max(temporal_patch_size, n_target - (n_target % temporal_patch_size))
        target_indices = np.linspace(0, max(total_frames - 1, 0), n_target).round().astype(int)
        for frame_idx in target_indices:
          cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
          ok, bgr = cap.read()
          if not ok or bgr is None:
            continue
          frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
          timestamps.append(round(float(frame_idx) / src_fps, 2))
      else:
        raw_frames: list[np.ndarray] = []
        while True:
          ok, bgr = cap.read()
          if not ok or bgr is None:
            break
          raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not raw_frames:
          raise ValueError(f"Video {path} has 0 readable frames.")
        duration = len(raw_frames) / src_fps
        n_target = min(max_frames, max(temporal_patch_size, int(round(duration * fps))))
        if n_target % temporal_patch_size != 0:
          n_target = max(temporal_patch_size, n_target - (n_target % temporal_patch_size))
        for frame_idx in np.linspace(0, len(raw_frames) - 1, n_target).round().astype(int):
          frames_rgb.append(raw_frames[int(frame_idx)])
          timestamps.append(round(float(frame_idx) / src_fps, 2))
    finally:
      cap.release()

  if not frames_rgb:
    raise ValueError(f"Decoded 0 frames from video {path}.")

  # Ensure frame count is a multiple of temporal_patch_size.
  while len(frames_rgb) % temporal_patch_size != 0:
    frames_rgb.append(frames_rgb[-1])
    timestamps.append(timestamps[-1])

  h0, w0 = frames_rgb[0].shape[:2]
  per_frame_max_pixels = max(min_pixels, total_pixels // max(len(frames_rgb), 1))
  target_h, target_w = smart_resize(
      h0,
      w0,
      factor=factor,
      min_pixels=min_pixels,
      max_pixels=per_frame_max_pixels,
  )
  pil_frames = [
      Image.fromarray(arr).resize((target_w, target_h), Image.Resampling.BICUBIC)
      for arr in frames_rgb
  ]
  return pil_frames, timestamps


def patchify_images_qwen(
    images: Sequence[Image.Image],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    min_pixels: int = 56 * 56,
    max_pixels: int = 1280 * 28 * 28,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, np.ndarray]:
  """Pure-NumPy/PIL Qwen3-VL / Qwen3.5 image patchifier matching HF processor.

  Returns:
    pixel_values: `[total_patches, 3 * temporal_patch_size * patch_size^2]` fp32
    grid_thw: `[num_images, 3]` int32 `(1, grid_h, grid_w)`
  """
  factor = patch_size * spatial_merge_size
  mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 3, 1, 1)
  std = np.asarray(image_std, dtype=np.float32).reshape(1, 3, 1, 1)
  all_patches: list[np.ndarray] = []
  grids: list[tuple[int, int, int]] = []
  for img in images:
    rgb = img.convert("RGB")
    rh, rw = smart_resize(
        rgb.height,
        rgb.width,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    resized = rgb.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # [H, W, 3]
    arr = arr.transpose(2, 0, 1)[None, ...]  # [1, 3, H, W]
    arr = (arr - mean) / std
    # Repeat along temporal axis to match temporal_patch_size=2 for still images.
    frames = np.repeat(arr, temporal_patch_size, axis=0)  # [T_p, 3, H, W]
    grid_t = 1
    grid_h = rh // patch_size
    grid_w = rw // patch_size
    patches = frames.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // spatial_merge_size,
        spatial_merge_size,
        patch_size,
        grid_w // spatial_merge_size,
        spatial_merge_size,
        patch_size,
    )
    # HF Qwen2VLImageProcessor transpose order:
    # (grid_t, grid_h//m, grid_w//m, m, m, C, T_p, P, P)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = patches.reshape(
        grid_t * grid_h * grid_w,
        3 * temporal_patch_size * patch_size * patch_size,
    )
    all_patches.append(patches)
    grids.append((grid_t, grid_h, grid_w))
  return (
      np.concatenate(all_patches, axis=0).astype(np.float32),
      np.asarray(grids, dtype=np.int32),
  )


def patchify_video_qwen(
    frames: Sequence[Image.Image],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, np.ndarray]:
  """Patchifies pre-resized video frames `[T_raw, H, W, 3]` into Qwen3.5 video patches."""
  if not frames:
    raise ValueError("Video must have at least one frame.")
  padded = list(frames)
  while len(padded) % temporal_patch_size != 0:
    padded.append(padded[-1])
  w, h = padded[0].size
  mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 3, 1, 1)
  std = np.asarray(image_std, dtype=np.float32).reshape(1, 3, 1, 1)
  arr = np.stack(
      [np.asarray(f.convert("RGB"), dtype=np.float32) / 255.0 for f in padded],
      axis=0,
  ).transpose(0, 3, 1, 2)  # [T_raw, 3, H, W]
  arr = (arr - mean) / std
  grid_t = len(padded) // temporal_patch_size
  grid_h = h // patch_size
  grid_w = w // patch_size
  patches = arr.reshape(
      grid_t,
      temporal_patch_size,
      3,
      grid_h // spatial_merge_size,
      spatial_merge_size,
      patch_size,
      grid_w // spatial_merge_size,
      spatial_merge_size,
      patch_size,
  ).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
  patches = patches.reshape(
      grid_t * grid_h * grid_w,
      3 * temporal_patch_size * patch_size * patch_size,
  )
  return (
      patches.astype(np.float32),
      np.asarray([[grid_t, grid_h, grid_w]], dtype=np.int32),
  )


class VisionFeatureCache:
  """Content-addressed LRU (+ optional disk) cache for frozen vision features.

  Mirrors Miles's `--sglang-enable-token-space-preprocess-cache`: when running
  `num_generations=8` rollouts per prompt or multiple PPO epochs, each unique
  image/video runs through the frozen vision tower only once.
  """

  def __init__(
      self,
      *,
      max_entries: int = 1024,
      cache_dir: str | Path | None = None,
  ):
    self._max_entries = max(1, int(max_entries))
    self._cache_dir = Path(cache_dir) if cache_dir else None
    if self._cache_dir is not None:
      self._cache_dir.mkdir(parents=True, exist_ok=True)
    self._mem: collections.OrderedDict[
        str, tuple[np.ndarray, list[np.ndarray]]
    ] = collections.OrderedDict()

  @staticmethod
  def key_for(
      pixel_values: np.ndarray,
      grid_thw: np.ndarray,
      model_tag: str = "",
  ) -> str:
    h = hashlib.sha256()
    h.update(model_tag.encode("utf-8"))
    h.update(np.asarray(grid_thw, dtype=np.int32).tobytes())
    pv = np.asarray(pixel_values, dtype=np.float32)
    h.update(str(pv.shape).encode("utf-8"))
    h.update(pv.tobytes())
    return h.hexdigest()

  def get(self, key: str) -> tuple[np.ndarray, list[np.ndarray]] | None:
    if key in self._mem:
      self._mem.move_to_end(key)
      return self._mem[key]
    if self._cache_dir is not None:
      path = self._cache_dir / f"{key}.npz"
      if path.is_file():
        with np.load(path) as data:
          vis = data["visual_embeds"]
          k = int(data["num_deepstack"])
          ds = [data[f"ds_{i}"] for i in range(k)]
        self._put_mem(key, (vis, ds))
        return vis, ds
    return None

  def _put_mem(
      self, key: str, value: tuple[np.ndarray, list[np.ndarray]]
  ) -> None:
    self._mem[key] = value
    self._mem.move_to_end(key)
    while len(self._mem) > self._max_entries:
      self._mem.popitem(last=False)

  def put(
      self, key: str, visual_embeds: np.ndarray, deepstack: list[np.ndarray]
  ) -> None:
    self._put_mem(key, (visual_embeds, deepstack))
    if self._cache_dir is not None:
      path = self._cache_dir / f"{key}.npz"
      if not path.exists():
        payload = {
            "visual_embeds": np.asarray(visual_embeds),
            "num_deepstack": np.int32(len(deepstack)),
            **{f"ds_{i}": np.asarray(d) for i, d in enumerate(deepstack)},
        }
        np.savez(path, **payload)


class QwenVLMediaProcessor:
  """Unified media processor for Qwen3-VL and Qwen3.5 images & videos.

  Uses HuggingFace `AutoProcessor` when available (guaranteeing exact parity
  with HF & vLLM-TPU token expansion and patch preprocessing), with a pure
  NumPy/PIL fallback when offline or in lightweight unit tests.
  """

  def __init__(
      self,
      *,
      hf_processor: Any = None,
      image_token_id: int = 151655,
      video_token_id: int = 151656,
      vision_start_token_id: int = 151652,
      vision_end_token_id: int = 151653,
      patch_size: int = 16,
      temporal_patch_size: int = 2,
      spatial_merge_size: int = 2,
      min_pixels: int = 56 * 56,
      max_pixels: int = 1280 * 28 * 28,
  ):
    self.hf_processor = hf_processor
    self.image_token_id = int(image_token_id)
    self.video_token_id = int(video_token_id)
    self.vision_start_token_id = int(vision_start_token_id)
    self.vision_end_token_id = int(vision_end_token_id)
    self.patch_size = int(patch_size)
    self.temporal_patch_size = int(temporal_patch_size)
    self.spatial_merge_size = int(spatial_merge_size)
    self.min_pixels = int(min_pixels)
    self.max_pixels = int(max_pixels)

  def process_images(
      self, images: Sequence[Image.Image]
  ) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(pixel_values, image_grid_thw)` for a list of PIL images."""
    if self.hf_processor is not None and hasattr(
        self.hf_processor, "image_processor"
    ):
      out = self.hf_processor.image_processor(
          images=[im.convert("RGB") for im in images],
          return_tensors="np",
      )
      return (
          np.asarray(out["pixel_values"], dtype=np.float32),
          np.asarray(out["image_grid_thw"], dtype=np.int32),
      )
    return patchify_images_qwen(
        images,
        patch_size=self.patch_size,
        temporal_patch_size=self.temporal_patch_size,
        spatial_merge_size=self.spatial_merge_size,
        min_pixels=self.min_pixels,
        max_pixels=self.max_pixels,
    )

  def process_video(
      self,
      video_path: str | Path,
      *,
      fps: float = 2.0,
      max_frames: int = 448,
      min_pixels: int = 65536,
      total_pixels: int = 14680064,
  ) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Decodes and patchifies a video with Miles TimeLens sampling parameters."""
    frames, timestamps = decode_video_frames_timelens(
        video_path,
        fps=fps,
        max_frames=max_frames,
        min_pixels=min_pixels,
        total_pixels=total_pixels,
        factor=self.patch_size * self.spatial_merge_size,
        temporal_patch_size=self.temporal_patch_size,
    )
    pv, grid_thw = patchify_video_qwen(
        frames,
        patch_size=self.patch_size,
        temporal_patch_size=self.temporal_patch_size,
        spatial_merge_size=self.spatial_merge_size,
    )
    return pv, grid_thw, timestamps

  def expand_image_tokens(
      self,
      token_ids: Sequence[int] | np.ndarray,
      image_grid_thw: np.ndarray,
  ) -> np.ndarray:
    """Expands each single `image_token_id` to `(t*h*w)//merge^2` placeholders."""
    merge_sq = self.spatial_merge_size**2
    grids = np.asarray(image_grid_thw, dtype=np.int32).reshape(-1, 3)
    grid_iter = iter(grids)
    expanded: list[int] = []
    for tok in np.asarray(token_ids, dtype=np.int32).tolist():
      if tok == self.image_token_id:
        t, h, w = next(grid_iter)
        count = int(t * h * w) // merge_sq
        expanded.extend([self.image_token_id] * count)
      else:
        expanded.append(int(tok))
    return np.asarray(expanded, dtype=np.int32)

  def compute_positions(
      self,
      input_ids: np.ndarray,
      *,
      image_grid_thw: np.ndarray | None = None,
      video_grid_thw: np.ndarray | None = None,
      attention_mask: np.ndarray | None = None,
      segment_ids: np.ndarray | None = None,
  ) -> np.ndarray:
    return compute_mrope_positions(
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        image_token_id=self.image_token_id,
        video_token_id=self.video_token_id,
        spatial_merge_size=self.spatial_merge_size,
        attention_mask=attention_mask,
        segment_ids=segment_ids,
    )
