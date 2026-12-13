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

"""Native Tunix multimodal SFT helpers (mirrors Miles' `run_geo3k_vlm_sft.sh`).

Supports Gemma 3 (`images`), Qwen3-VL (`visual_embeds` + `deepstack_embeds` +
3D `mrope_positions`), and Qwen3.5 (`visual_embeds` + 3D `mrope_positions`).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import Any

import flax
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import geo3k
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import vision
from tunix.models.qwen3_vl import processor as qwen_vl_proc
from tunix.models.qwen3_vl import vision as qwen_vl_vision
from tunix.processors import image_processor
from tunix.rl import common as rl_common


@flax.struct.dataclass
class VlmSftBatch:
  """Fixed-shape visual SFT batch for Gemma 3, Qwen3-VL, or Qwen3.5."""

  input_tokens: Any  # [B, L] int32
  loss_mask: Any  # [B, L] float32 (1 on assistant tokens, 0 elsewhere)
  token_mask: Any  # [B, L] bool (1 on valid tokens, 0 on padding)
  images: Any = None  # [B, N, H, W, 3] float32 (Gemma 3)
  visual_embeds: Any = None  # [B, V_max, D] float32 (Qwen VL)
  deepstack_embeds: Any = None  # [B, K, V_max, D] float32 (Qwen3-VL)
  mrope_positions: Any = None  # [B, 3, L] int32 (Qwen VL)


def build_geo3k_sft_batch(
    tasks: Sequence[data.VisionTask],
    tokenizer: gemma3_vision_tokenizer.Gemma3VisionTokenizer,
    *,
    max_seq_len: int,
    max_images: int = 1,
    vision_config: vision.SigLIPConfig | None = None,
) -> VlmSftBatch:
  """Tokenizes GEO3K `(prompt, answer)` pairs into a padded Gemma 3 SFT batch."""
  vcfg = vision_config or vision.SigLIPConfig()
  proc = image_processor.ImageProcessor(vcfg)
  image_block = (
      "\n\n<start_of_image>"
      + gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN * vcfg.num_mm_tokens_per_image
      + "<end_of_image>\n\n"
  )
  pad_id = tokenizer.pad_id()
  bos_id = tokenizer.bos_id()

  batch_size = len(tasks)
  input_tokens = np.full((batch_size, max_seq_len), pad_id, dtype=np.int32)
  loss_mask = np.zeros((batch_size, max_seq_len), dtype=np.float32)
  token_mask = np.zeros((batch_size, max_seq_len), dtype=np.bool_)
  images = np.zeros(
      (batch_size, max_images, vcfg.image_height, vcfg.image_width, 3),
      dtype=np.float32,
  )

  for idx, task in enumerate(tasks):
    pil_imgs = [data.open_image(src) for src in task.images]
    if not 0 < len(pil_imgs) <= max_images:
      raise ValueError(
          f"Task {task.task_id} has {len(pil_imgs)} images; max_images={max_images}."
      )
    for img_idx, im in enumerate(pil_imgs):
      images[idx, img_idx] = proc.preprocess_image(np.asarray(im))

    question = geo3k.geo3k_prompt_text(task, crop=False)
    markers = len(native._IMAGE_MARKER.findall(question))  # pylint: disable=protected-access
    if not markers:
      expanded_q = image_block * len(pil_imgs) + question
    elif markers == len(pil_imgs):
      expanded_q = native._IMAGE_MARKER.sub(lambda _: image_block, question)  # pylint: disable=protected-access
    else:
      raise ValueError(
          f"Prompt has {markers} image markers for {len(pil_imgs)} images."
      )
    prompt_str = (
        "<start_of_turn>user\n"
        + expanded_q
        + "<end_of_turn>\n<start_of_turn>model\n"
    )
    ans = str(task.answer)
    target_str = (
        (ans if "\\boxed" in ans else f"Answer: \\boxed{{{ans}}}")
        + "<end_of_turn>\n"
    )
    p_ids = [bos_id] + list(tokenizer.encode(prompt_str))
    t_ids = list(tokenizer.encode(target_str))
    full_ids = p_ids + t_ids
    if len(full_ids) > max_seq_len:
      raise ValueError(
          f"Visual SFT sample {task.task_id} length {len(full_ids)} exceeds"
          f" max_seq_len={max_seq_len}; refusing to truncate image context."
      )
    input_tokens[idx, : len(full_ids)] = full_ids
    token_mask[idx, : len(full_ids)] = True
    loss_mask[idx, len(p_ids) : len(full_ids)] = 1.0

  return VlmSftBatch(
      input_tokens=input_tokens,
      loss_mask=loss_mask,
      token_mask=token_mask,
      images=images,
  )


def build_qwen_geo3k_sft_batch(
    tasks: Sequence[data.VisionTask],
    tokenizer: Any,
    vision_encoder: qwen_vl_vision.Qwen3VisionTower,
    processor: qwen_vl_proc.QwenVLMediaProcessor,
    *,
    max_seq_len: int,
    max_visual_tokens: int | None = None,
    feature_cache: qwen_vl_proc.VisionFeatureCache | None = None,
    vision_jit_fn: Any = None,
    enable_thinking: bool = False,
    model_tag: str = "qwen_sft",
) -> VlmSftBatch:
  """Tokenizes GEO3K pairs into a Qwen3-VL / Qwen3.5 visual SFT batch."""
  pad_id = int(
      tokenizer.pad_token_id
      if getattr(tokenizer, "pad_token_id", None) is not None
      else tokenizer.eos_token_id
  )
  batch_size = len(tasks)
  input_tokens = np.full((batch_size, max_seq_len), pad_id, dtype=np.int32)
  loss_mask = np.zeros((batch_size, max_seq_len), dtype=np.float32)
  token_mask = np.zeros((batch_size, max_seq_len), dtype=np.bool_)
  mrope_positions = np.zeros((batch_size, 3, max_seq_len), dtype=np.int32)

  row_vis: list[np.ndarray] = []
  row_ds: list[list[np.ndarray]] = []
  merge_sq = processor.spatial_merge_size**2

  for idx, task in enumerate(tasks):
    pil_imgs = [data.open_image(src) for src in task.images]
    pv, grid_thw = processor.process_images(pil_imgs)

    vis = None
    ds_list: list[np.ndarray] = []
    if feature_cache is not None:
      key = feature_cache.key_for(pv, grid_thw, model_tag=model_tag)
      cached = feature_cache.get(key)
      if cached is not None:
        vis, ds_list = cached
    if vis is None:
      vis, ds_list = vision_encoder.encode_patches(
          pv, grid_thw, jit_fn=vision_jit_fn
      )
      vis = np.asarray(vis, dtype=np.float32)
      ds_list = [np.asarray(d, dtype=np.float32) for d in ds_list]
      if feature_cache is not None:
        feature_cache.put(key, vis, ds_list)

    row_vis.append(vis)
    row_ds.append(ds_list)

    blocks = [
        "<|vision_start|>"
        + ("<|image_pad|>" * (int(t * h * w) // merge_sq))
        + "<|vision_end|>"
        for t, h, w in grid_thw.tolist()
    ]
    question = geo3k.geo3k_prompt_text(task, crop=False)
    markers = list(native._IMAGE_MARKER.finditer(question))  # pylint: disable=protected-access
    if not markers:
      expanded_q = "".join(blocks) + question
    elif len(markers) == len(blocks):
      b_iter = iter(blocks)
      expanded_q = native._IMAGE_MARKER.sub(lambda _: next(b_iter), question)  # pylint: disable=protected-access
    else:
      raise ValueError(
          f"Prompt has {len(markers)} image markers for {len(blocks)} images."
      )

    think_prefix = "" if enable_thinking else ""
    prompt_str = (
        f"<|im_start|>user\n{expanded_q}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_prefix}"
    )
    ans = str(task.answer)
    target_str = (
        (ans if "\\boxed" in ans else f"Answer: \\boxed{{{ans}}}")
        + "<|im_end|>\n"
    )
    p_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    t_ids = list(tokenizer.encode(target_str, add_special_tokens=False))
    full_ids = p_ids + t_ids
    if len(full_ids) > max_seq_len:
      raise ValueError(
          f"Qwen VLM SFT sample {task.task_id} length {len(full_ids)} exceeds"
          f" max_seq_len={max_seq_len}; refusing to truncate image context."
      )
    input_tokens[idx, : len(full_ids)] = full_ids
    token_mask[idx, : len(full_ids)] = True
    loss_mask[idx, len(p_ids) : len(full_ids)] = 1.0
    pos = processor.compute_positions(
        np.asarray(full_ids, dtype=np.int32),
        image_grid_thw=grid_thw,
    )
    mrope_positions[idx, :, : len(full_ids)] = pos

  v_max = (
      int(max_visual_tokens)
      if max_visual_tokens is not None
      else max(v.shape[0] for v in row_vis)
  )
  dim = row_vis[0].shape[1]
  visual_embeds = np.zeros((batch_size, v_max, dim), dtype=np.float32)
  num_ds = len(row_ds[0]) if row_ds else 0
  deepstack_embeds = (
      np.zeros((batch_size, num_ds, v_max, dim), dtype=np.float32)
      if num_ds > 0
      else None
  )
  for idx, (vis, ds_list) in enumerate(zip(row_vis, row_ds, strict=True)):
    if vis.shape[0] > v_max:
      raise ValueError(
          f"Sample visual tokens {vis.shape[0]} exceeds max_visual_tokens={v_max}."
      )
    visual_embeds[idx, : vis.shape[0]] = vis
    if deepstack_embeds is not None:
      for k_idx, d_arr in enumerate(ds_list):
        deepstack_embeds[idx, k_idx, : vis.shape[0]] = d_arr

  return VlmSftBatch(
      input_tokens=input_tokens,
      loss_mask=loss_mask,
      token_mask=token_mask,
      visual_embeds=visual_embeds,
      deepstack_embeds=deepstack_embeds,
      mrope_positions=mrope_positions,
  )


def vlm_sft_loss_fn(
    model: nnx.Module,
    batch: VlmSftBatch,
    pad_id: int = 0,
    eos_id: int = 1,
    chunk_size: int = 0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Assistant-only cross-entropy loss for Gemma 3, Qwen3-VL, or Qwen3.5."""
  graphdef, state = nnx.split(model)
  tokens = jnp.asarray(batch.input_tokens)
  tmask = jnp.asarray(batch.token_mask, dtype=jnp.bool_)
  lmask = jnp.asarray(batch.loss_mask, dtype=jnp.float32)

  # Next-token prediction: score tokens[:, 1:] conditioned on tokens[:, :-1].
  logps = rl_common.compute_per_token_logps(
      graphdef,
      state,
      prompt_tokens=tokens[:, :1],
      completion_tokens=tokens[:, 1:],
      pad_id=pad_id,
      eos_id=eos_id,
      images=(
          None
          if batch.images is None
          else jnp.asarray(batch.images, dtype=jnp.float32)
      ),
      visual_embeds=(
          None
          if batch.visual_embeds is None
          else jnp.asarray(batch.visual_embeds, dtype=jnp.float32)
      ),
      deepstack_embeds=(
          None
          if batch.deepstack_embeds is None
          else jnp.asarray(batch.deepstack_embeds, dtype=jnp.float32)
      ),
      mrope_positions=(
          None
          if batch.mrope_positions is None
          else jnp.asarray(batch.mrope_positions, dtype=jnp.int32)
      ),
      stop_gradient=False,
      chunk_size=chunk_size,
      token_mask=tmask,
  )
  target_mask = lmask[:, 1:]
  denom = jnp.maximum(jnp.sum(target_mask), 1.0)
  nll = -jnp.sum(logps * target_mask) / denom
  return nll, {"sft_loss": nll, "num_loss_tokens": jnp.sum(target_mask)}
