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

"""Native Tunix multimodal SFT helper (mirrors Miles' `run_geo3k_vlm_sft.sh`)."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import geo3k
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import vision
from tunix.processors import image_processor
from tunix.rl import common as rl_common


@dataclasses.dataclass
class VlmSftBatch:
  """Fixed-shape visual SFT batch matching Gemma 3 image attention rules."""

  input_tokens: np.ndarray  # [B, L]
  loss_mask: np.ndarray  # [B, L] float32 (1 on assistant tokens, 0 elsewhere)
  token_mask: np.ndarray  # [B, L] bool (1 on valid tokens, 0 on padding)
  images: np.ndarray  # [B, N, H, W, 3] float32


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


def vlm_sft_loss_fn(
    model: nnx.Module,
    batch: VlmSftBatch,
    pad_id: int = 0,
    eos_id: int = 1,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Assistant-only cross-entropy loss using Gemma 3's exact vision attention."""
  graphdef, state = nnx.split(model)
  tokens = jnp.asarray(batch.input_tokens)
  tmask = jnp.asarray(batch.token_mask, dtype=jnp.bool_)
  lmask = jnp.asarray(batch.loss_mask, dtype=jnp.float32)
  imgs = jnp.asarray(batch.images, dtype=jnp.float32)

  # Next-token prediction: score tokens[:, 1:] conditioned on tokens[:, :-1].
  logps = rl_common.compute_per_token_logps(
      graphdef,
      state,
      prompt_tokens=tokens[:, :1],
      completion_tokens=tokens[:, 1:],
      pad_id=pad_id,
      eos_id=eos_id,
      images=imgs,
      stop_gradient=False,
      token_mask=tmask,
  )
  target_mask = lmask[:, 1:]
  denom = jnp.maximum(jnp.sum(target_mask), 1.0)
  nll = -jnp.sum(logps * target_mask) / denom
  return nll, {"sft_loss": nll, "num_loss_tokens": jnp.sum(target_mask)}
