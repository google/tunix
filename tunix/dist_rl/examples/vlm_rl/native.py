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

"""Task registrations for native Tunix Gemma 3/4 and Qwen3-VL/3.5 VLM & Audio RL."""

import functools
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

import grain
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from tunix.dist_rl.common import registry
from tunix.dist_rl.examples.vlm_rl.tasks import avqa
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import geo3k
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import vision
from tunix.models.qwen3_vl import processor as qwen_vl_proc
from tunix.models.qwen3_vl import vision as qwen_vl_vision
from tunix.processors import image_processor
from tunix.rl.agentic.agents import model_agent
from tunix.rl.agentic.environments import base_environment

_VISION = vision.SigLIPConfig()
_IMAGE_BLOCK = (
    "\n\n<start_of_image>"
    + gemma3_vision_tokenizer.IMAGE_SOFT_TOKEN * _VISION.num_mm_tokens_per_image
    + "<end_of_image>\n\n"
)
_IMAGE_MARKER = re.compile(r"<image>|<start_of_image>")
_AUDIO_MARKER = re.compile(r"<audio>|<\|audio\|>")
_TASKS = frozenset({"geo3k", "geo3k-multi", "timelens", "avqa"})


def _image_prompt(prompt: str, count: int) -> str:
  markers = len(_IMAGE_MARKER.findall(prompt))
  if not markers:
    return _IMAGE_BLOCK * count + prompt
  if markers != count:
    raise ValueError(f"Prompt has {markers} image markers for {count} images.")
  return _IMAGE_MARKER.sub(lambda _: _IMAGE_BLOCK, prompt)


def _video_frames(
    path: Path, count: int, *, fps: float | None = None
) -> tuple[list[np.ndarray], list[float]]:
  """Decode timestamped frames up to `count`, optionally capped by `fps`."""
  if fps is not None and (not math.isfinite(fps) or fps <= 0):
    raise ValueError(f"fps must be positive and finite, got {fps!r}.")

  try:
    import av  # pylint: disable=g-import-not-at-top

    with av.open(str(path)) as container:
      if not container.streams.video:
        raise ValueError(f"No video stream in {path}.")
      stream = container.streams.video[0]
      duration = (
          float(stream.duration * stream.time_base)
          if stream.duration is not None and stream.time_base is not None
          else (container.duration or 0) / av.time_base
      )
      if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Video {path} has no valid duration.")
      effective_count = count
      if fps is not None:
        effective_count = max(1, min(count, int(math.floor(duration * fps))))
      targets = np.linspace(0, duration, effective_count + 2)[1:-1]
      origin = None
      frames, times = [], []
      for frame in container.decode(stream):
        if frame.time is None:
          raise ValueError(f"Video {path} has a frame without a timestamp.")
        if origin is None:
          origin = frame.time
        stamp = frame.time - origin
        if stamp < targets[len(frames)]:
          continue
        rgb = frame.to_ndarray(format="rgb24")
        while len(frames) < effective_count and stamp >= targets[len(frames)]:
          frames.append(rgb)
          times.append(stamp)
        if len(frames) == effective_count:
          return frames, times
    raise ValueError(
        f"Video {path} ended before all {effective_count} sample times."
    )
  except ImportError:
    import cv2  # pylint: disable=g-import-not-at-top

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
      raise FileNotFoundError(f"Could not open video with cv2: {path}")
    try:
      src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
      if src_fps <= 0:
        src_fps = 25.0
      total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
      if total_frames <= 0:
        all_rgb = []
        while True:
          ok, bgr = cap.read()
          if not ok or bgr is None:
            break
          all_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not all_rgb:
          raise ValueError(f"Video {path} has no readable frames.")
        duration = len(all_rgb) / src_fps
        effective_count = (
            max(1, min(count, int(math.floor(duration * fps))))
            if fps is not None
            else count
        )
        idxs = (
            np.linspace(0, len(all_rgb) - 1, effective_count)
            .round()
            .astype(int)
        )
        return [all_rgb[int(i)] for i in idxs], [
            float(i) / src_fps for i in idxs
        ]
      duration = total_frames / src_fps
      effective_count = (
          max(1, min(count, int(math.floor(duration * fps))))
          if fps is not None
          else count
      )
      idxs = (
          np.linspace(0, max(total_frames - 1, 0), effective_count)
          .round()
          .astype(int)
      )
      frames, times = [], []
      for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok and bgr is not None:
          frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
          times.append(float(i) / src_fps)
      if not frames:
        raise ValueError(f"Video {path} produced 0 frames via cv2.")
      return frames, times
    finally:
      cap.release()


@registry.register_env("vlm_rl")
class VisionEnv(base_environment.BaseTaskEnv):
  """Keeps Gemma image tensors in the order of the episode's placeholders."""

  def __init__(
      self,
      *,
      task: data.VisionTask,
      kind: str,
      max_images: int,
      crop: bool = False,
      max_steps: int | None = None,
      video_fps: float | None = None,
      group_index: int = 0,
      num_generations: int = 1,
      policy_version: int = 0,
      **extra_kwargs: Any,
  ):
    if kind not in _TASKS or max_images < 1:
      raise ValueError(
          "VisionEnv requires a known task kind and max_images >= 1."
      )
    resolved_max_steps = (
        int(max_steps)
        if max_steps is not None
        else (3 if kind == "geo3k-multi" else 1)
    )
    if resolved_max_steps < 1:
      raise ValueError("VisionEnv requires max_steps >= 1.")
    super().__init__(
        task={"task_id": task.task_id, "kind": kind},
        max_steps=resolved_max_steps,
        group_index=group_index,
        num_generations=num_generations,
        policy_version=policy_version,
        **extra_kwargs,
    )
    self.vision_task = task
    self.task = task  # Preserve attribute expected by callers/tests.
    self.kind = kind
    self.max_images = max_images
    self.crop = crop
    self.video_fps = video_fps
    self.processor = image_processor.ImageProcessor(_VISION)
    self._images: list[np.ndarray] = []
    self._crop_env: geo3k.Geo3kCropEnvironment | None = None
    self._assistant_actions: list[str] = []
    self._scored_terminal: bool = False
    if kind == "geo3k-multi":
      self.final_reward_fn = self._multi_turn_fallback_reward

  def _multi_turn_fallback_reward(self) -> float:
    if self._scored_terminal or not self._assistant_actions:
      return 0.0
    self._scored_terminal = True
    return geo3k.geometry_reward(
        "\n".join(self._assistant_actions), str(self.vision_task.answer)
    )

  def _initial_observation(self) -> str:
    self._assistant_actions = []
    self._scored_terminal = False
    if self.kind == "timelens":
      frames, times = _video_frames(
          self.vision_task.videos[0], self.max_images, fps=self.video_fps
      )
      self._images = [
          self.processor.preprocess_image(frame) for frame in frames
      ]
      panels = "".join(
          f"Frame at {stamp:.2f} seconds:{_IMAGE_BLOCK}" for stamp in times
      )
      return panels + str(self.vision_task.prompt).removeprefix("<video>")

    images = [data.open_image(source) for source in self.vision_task.images]
    if not 0 < len(images) <= self.max_images:
      raise ValueError("GEO3K images exceed the configured image bucket.")
    self._images = [
        self.processor.preprocess_image(np.asarray(im)) for im in images
    ]
    if self.kind == "geo3k-multi":
      self._crop_env = geo3k.Geo3kCropEnvironment(
          images,
          str(self.vision_task.answer),
          max_turns=self.max_steps,
          allow_crop=self.crop,
      )
    question = geo3k.geo3k_prompt_text(self.vision_task, crop=self.crop)
    if self.crop:
      dimensions = ", ".join(
          f"image {index}: {im.width}x{im.height} pixels"
          for index, im in enumerate(images)
      )
      question = f"{question}\n{dimensions}."
    return _image_prompt(question, len(images))

  def get_rollout_images(self) -> np.ndarray:
    return np.stack(self._images)

  def _step_impl(self, action: str) -> base_environment.EnvStepResult:
    self._assistant_actions.append(action)
    if self.kind == "timelens":
      # TimeLens uses a reward function after the sampler reports truncation.
      return base_environment.EnvStepResult(
          observation=None, reward=0.0, done=True, info={}
      )
    if self._crop_env is not None:
      observation = self._crop_env.step(action)
      if observation is not None:
        if observation.done:
          # Grade the last \boxed{} across all assistant turns so multi-turn
          # episodes match Miles' rm_type=math grading over full responses.
          self._scored_terminal = True
          reward = geo3k.geometry_reward(
              "\n".join(self._assistant_actions), str(self.vision_task.answer)
          )
          return base_environment.EnvStepResult(
              observation=None, reward=reward, done=True, info={}
          )
        message = observation.feedback
        if observation.image is not None:
          if len(self._images) == self.max_images:
            self._crop_env.images.pop()
            return base_environment.EnvStepResult(
                observation="Image budget reached. Give your final answer.",
                reward=0.0,
                done=False,
                info={},
            )
          self._images.append(
              self.processor.preprocess_image(np.asarray(observation.image))
          )
          message += _IMAGE_BLOCK
        return base_environment.EnvStepResult(
            observation=message, reward=0.0, done=False, info={}
        )
    self._scored_terminal = True
    return base_environment.EnvStepResult(
        observation=None,
        reward=geo3k.geometry_reward(
            "\n".join(self._assistant_actions), str(self.vision_task.answer)
        ),
        done=True,
        info={},
    )


_QWEN_VISION_CACHE_LOCK = threading.Lock()
_QWEN_ENCODE_LOCKS: dict[str, threading.Lock] = {}
_QWEN_VISION_TOWERS: dict[str, tuple[qwen_vl_vision.Qwen3VisionTower, Any]] = {}
_QWEN_FEATURE_CACHES: dict[str, qwen_vl_proc.VisionFeatureCache] = {}
_QWEN_PROCESSORS: dict[str, qwen_vl_proc.QwenVLMediaProcessor] = {}


def _resolve_qwen_token_ids(
    model_family: str, model_path: str | None = None
) -> tuple[int, int, int, int]:
  """Returns `(vision_start_id, vision_end_id, image_token_id, video_token_id)`."""
  if model_path and os.path.isfile(os.path.join(model_path, "config.json")):
    cfg = json.loads(
        open(os.path.join(model_path, "config.json"), encoding="utf-8").read()
    )
    if "image_token_id" in cfg and "video_token_id" in cfg:
      return (
          int(cfg.get("vision_start_token_id", 151652)),
          int(cfg.get("vision_end_token_id", 151653)),
          int(cfg["image_token_id"]),
          int(cfg["video_token_id"]),
      )
  fam = model_family.lower()
  if "3.5" in fam or "3p5" in fam or "3.8" in fam:
    return (248053, 248054, 248056, 248057)
  return (151652, 151653, 151655, 151656)


def _get_qwen_processor(
    model_family: str,
    model_path: str | None = None,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> qwen_vl_proc.QwenVLMediaProcessor:
  key = f"{model_family}|{model_path or ''}|{min_pixels}|{max_pixels}"
  with _QWEN_VISION_CACHE_LOCK:
    if key in _QWEN_PROCESSORS:
      return _QWEN_PROCESSORS[key]
    vs_id, ve_id, img_id, vid_id = _resolve_qwen_token_ids(
        model_family, model_path
    )
    hf_proc = None
    eff_min, eff_max = min_pixels, max_pixels
    if model_path and os.path.isdir(model_path):
      pp_path = os.path.join(model_path, "preprocessor_config.json")
      if os.path.isfile(pp_path):
        pp_cfg = json.loads(open(pp_path, encoding="utf-8").read())
        size_cfg = pp_cfg.get("size") or {}
        if "shortest_edge" in size_cfg:
          eff_min = max(eff_min, int(size_cfg["shortest_edge"]))
        if "longest_edge" in size_cfg:
          eff_max = min(eff_max, int(size_cfg["longest_edge"]))
      try:
        from transformers import AutoProcessor  # pylint: disable=g-import-not-at-top

        hf_proc = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
      except Exception:  # pylint: disable=broad-exception-caught
        hf_proc = None
    proc = qwen_vl_proc.QwenVLMediaProcessor(
        hf_processor=hf_proc,
        image_token_id=img_id,
        video_token_id=vid_id,
        vision_start_token_id=vs_id,
        vision_end_token_id=ve_id,
        min_pixels=eff_min,
        max_pixels=eff_max,
    )
    _QWEN_PROCESSORS[key] = proc
    return proc


def _get_qwen_feature_cache(
    cache_dir: str | None, max_entries: int = 4096
) -> qwen_vl_proc.VisionFeatureCache:
  key = f"{cache_dir or ''}|{max_entries}"
  with _QWEN_VISION_CACHE_LOCK:
    if key not in _QWEN_FEATURE_CACHES:
      _QWEN_FEATURE_CACHES[key] = qwen_vl_proc.VisionFeatureCache(
          max_entries=max_entries, cache_dir=cache_dir
      )
    return _QWEN_FEATURE_CACHES[key]


def _get_or_load_qwen_vision_tower(
    model_path: str,
) -> tuple[qwen_vl_vision.Qwen3VisionTower, Any]:
  with _QWEN_VISION_CACHE_LOCK:
    if model_path not in _QWEN_VISION_TOWERS:
      local_dir = model_path
      if not os.path.isdir(local_dir):
        from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

        local_dir = snapshot_download(repo_id=model_path)
      # Run standalone vision tower on CPU when vLLM owns the TPU devices so it
      # never contends with vLLM HBM, while VisionFeatureCache eliminates repeat
      # vision calls across generations & epochs.
      cpu_dev = jax.devices("cpu")[0]
      with jax.default_device(cpu_dev):
        tower = qwen_vl_vision.load_vision_tower_from_safetensors(
            local_dir, dtype=jnp.float32, param_dtype=jnp.float32
        )
        jit_fn = functools.partial(
            nnx.jit(lambda enc, *a: enc.forward_frames(*a)), tower
        )
      _QWEN_VISION_TOWERS[model_path] = (tower, jit_fn)
    return _QWEN_VISION_TOWERS[model_path]


@registry.register_env("qwen_vlm_rl")
class QwenVisionEnv(base_environment.BaseTaskEnv):
  """Qwen3-VL & Qwen3.5 VLM/Video RL environment matching Miles recipes.

  Supports GEO3K single-turn, GEO3K multi-turn (`calc_score` + `crop_image`),
  and TimeLens temporal video grounding (`fps=2.0`, up to `448` frames, dynamic
  pixel budget) across BOTH vLLM-TPU (`inprocess_vllm` / `vllm`) and native JAX
  (`vanilla`) samplers, with content-addressed `VisionFeatureCache` and exact
  3D interleaved mRoPE positions.
  """

  def __init__(
      self,
      *,
      task: data.VisionTask,
      kind: str,
      model_family: str = "qwen3_vl",
      model_path: str | None = None,
      max_images: int = 1,
      crop: bool = False,
      max_steps: int | None = None,
      video_fps: float = 2.0,
      max_frames: int = 448,
      min_pixels: int = 65536,
      max_pixels: int = 16777216,
      fixed_image_size: int | None = None,
      total_pixels: int = 14680064,
      feature_cache_dir: str | None = None,
      vllm_video_single_placeholder: bool = False,
      group_index: int = 0,
      num_generations: int = 1,
      policy_version: int = 0,
      **extra_kwargs: Any,
  ):
    if kind not in _TASKS or max_images < 1:
      raise ValueError(
          "QwenVisionEnv requires a known task kind and max_images >= 1."
      )
    resolved_max_steps = (
        int(max_steps)
        if max_steps is not None
        else (3 if kind == "geo3k-multi" else 1)
    )
    super().__init__(
        task={"task_id": task.task_id, "kind": kind},
        max_steps=resolved_max_steps,
        group_index=group_index,
        num_generations=num_generations,
        policy_version=policy_version,
        **extra_kwargs,
    )
    self.vision_task = task
    self.task = task
    self.kind = kind
    self.model_family = model_family
    self.model_path = model_path
    self.max_images = int(max_images)
    self.crop = bool(crop)
    self.video_fps = float(video_fps)
    self.max_frames = int(max_frames)
    self.min_pixels = int(min_pixels)
    self.max_pixels = int(max_pixels)
    self.fixed_image_size = (
        int(fixed_image_size) if fixed_image_size is not None else None
    )
    self.total_pixels = int(total_pixels)
    self.feature_cache_dir = feature_cache_dir
    self.vllm_video_single_placeholder = bool(vllm_video_single_placeholder)

    self.processor = _get_qwen_processor(
        model_family,
        model_path=model_path,
        min_pixels=self.min_pixels,
        max_pixels=self.max_pixels,
    )
    self.feature_cache = _get_qwen_feature_cache(feature_cache_dir)

    self._pil_images: list[Image.Image] = []
    self._image_pvs: list[np.ndarray] = []
    self._image_grids: list[np.ndarray] = []
    self._video_frames: list[Image.Image] | None = None
    self._video_pv: np.ndarray | None = None
    self._video_grid: np.ndarray | None = None
    self._video_timestamps: list[float] = []
    self._crop_env: geo3k.Geo3kCropEnvironment | None = None
    self._vision_tower_jit: Any = None
    self._assistant_actions: list[str] = []
    self._scored_terminal: bool = False
    if kind == "geo3k-multi":
      self.final_reward_fn = self._multi_turn_fallback_reward

  def _multi_turn_fallback_reward(self) -> float:
    if self._scored_terminal or not self._assistant_actions:
      return 0.0
    self._scored_terminal = True
    return geo3k.geometry_reward(
        "\n".join(self._assistant_actions), str(self.vision_task.answer)
    )

  def _prepare_pil_image(self, im: Image.Image) -> Image.Image:
    """Normalizes a PIL image so vLLM and JAX share identical patch grids."""
    im = im.convert("RGB")
    factor = self.processor.patch_size * self.processor.spatial_merge_size
    if self.fixed_image_size is not None:
      target = max(factor, (self.fixed_image_size // factor) * factor)
      w, h = im.size
      if (w, h) == (target, target):
        return im
      scale = float(target) / float(max(w, h))
      new_w = max(1, int(round(w * scale)))
      new_h = max(1, int(round(h * scale)))
      resized = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
      canvas = Image.new("RGB", (target, target), (255, 255, 255))
      canvas.paste(resized, ((target - new_w) // 2, (target - new_h) // 2))
      return canvas
    h_bar, w_bar = qwen_vl_proc.smart_resize(
        im.height,
        im.width,
        factor=factor,
        min_pixels=self.min_pixels,
        max_pixels=self.max_pixels,
    )
    if (im.height, im.width) != (h_bar, w_bar):
      im = im.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
    return im

  def _qwen_image_block(self, grid_thw: np.ndarray) -> str:
    t, h, w = [int(x) for x in np.asarray(grid_thw).reshape(-1)[:3]]
    merge_sq = self.processor.spatial_merge_size**2
    n_tok = (t * h * w) // merge_sq
    return "<|vision_start|>" + ("<|image_pad|>" * n_tok) + "<|vision_end|>"

  def _initial_observation(self) -> str:
    self._assistant_actions = []
    self._scored_terminal = False
    if self.kind == "timelens":
      frames, timestamps = qwen_vl_proc.decode_video_frames_timelens(
          self.vision_task.videos[0],
          fps=self.video_fps,
          max_frames=self.max_frames,
          min_pixels=self.min_pixels,
          total_pixels=self.total_pixels,
          factor=self.processor.patch_size * self.processor.spatial_merge_size,
          temporal_patch_size=self.processor.temporal_patch_size,
      )
      pv, grid_thw = qwen_vl_proc.patchify_video_qwen(
          frames,
          patch_size=self.processor.patch_size,
          temporal_patch_size=self.processor.temporal_patch_size,
          spatial_merge_size=self.processor.spatial_merge_size,
      )
      self._video_frames = frames
      self._video_pv = pv
      self._video_grid = grid_thw
      self._video_timestamps = timestamps
      if self.vllm_video_single_placeholder:
        video_str = "<|vision_start|><|video_pad|><|vision_end|>"
      else:
        grid_t, grid_h, grid_w = [int(x) for x in grid_thw[0]]
        merge_sq = self.processor.spatial_merge_size**2
        tokens_per_t = (grid_h * grid_w) // merge_sq
        tp = self.processor.temporal_patch_size
        parts = []
        for t_i in range(grid_t):
          ts = timestamps[min(t_i * tp, len(timestamps) - 1)]
          parts.append(
              f"<{ts:.1f} seconds><|vision_start|>"
              + ("<|video_pad|>" * tokens_per_t)
              + "<|vision_end|>"
          )
        video_str = "".join(parts)
      prompt_text = str(self.vision_task.prompt)
      if "<video>" in prompt_text:
        return prompt_text.replace("<video>", video_str, 1)
      return video_str + prompt_text

    pil_images = [
        self._prepare_pil_image(data.open_image(src))
        for src in self.vision_task.images
    ]
    if not 0 < len(pil_images) <= self.max_images:
      raise ValueError("GEO3K images exceed the configured max_images limit.")
    self._pil_images = pil_images
    self._image_pvs = []
    self._image_grids = []
    blocks: list[str] = []
    for im in pil_images:
      pv, grid = self.processor.process_images([im])
      self._image_pvs.append(pv)
      self._image_grids.append(grid)
      blocks.append(self._qwen_image_block(grid[0]))
    if self.kind == "geo3k-multi":
      self._crop_env = geo3k.Geo3kCropEnvironment(
          pil_images,
          str(self.vision_task.answer),
          max_turns=self.max_steps,
          allow_crop=self.crop,
      )
    question = geo3k.geo3k_prompt_text(self.vision_task, crop=self.crop)
    if self.crop:
      dimensions = ", ".join(
          f"image {idx}: {im.width}x{im.height} pixels"
          for idx, im in enumerate(pil_images)
      )
      question = f"{question}\n{dimensions}."
    markers = list(_IMAGE_MARKER.finditer(question))
    if not markers:
      return "".join(blocks) + question
    if len(markers) != len(blocks):
      raise ValueError(
          f"Prompt has {len(markers)} image markers for {len(blocks)} images."
      )
    block_iter = iter(blocks)
    return _IMAGE_MARKER.sub(lambda _: next(block_iter), question)

  def _encode_all_media(
      self,
      vision_encoder: qwen_vl_vision.Qwen3VisionTower | None,
      *,
      fallback_model_path: str | None = None,
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Encodes all episode images/video with SHA-256 `VisionFeatureCache`."""
    tower = vision_encoder
    jit_fn = None
    use_cpu_device = False
    resolved_model_path = self.model_path or fallback_model_path
    if tower is None:
      if not resolved_model_path:
        raise ValueError(
            "QwenVisionEnv requires either sampler `vision_encoder` or"
            " `env_kwargs.model_path` to encode visual features."
        )
      tower, jit_fn = _get_or_load_qwen_vision_tower(resolved_model_path)
      use_cpu_device = True
    else:
      if self._vision_tower_jit is None:
        self._vision_tower_jit = functools.partial(
            nnx.jit(lambda enc, *a: enc.forward_frames(*a)), tower
        )
      jit_fn = self._vision_tower_jit

    vis_chunks: list[np.ndarray] = []
    ds_chunks: list[list[np.ndarray]] = []
    model_tag = f"{self.model_family}:{resolved_model_path or id(tower)}"

    media_items: list[tuple[np.ndarray, np.ndarray]] = []
    if self._video_pv is not None and self._video_grid is not None:
      media_items.append((self._video_pv, self._video_grid))
    for pv, grid in zip(self._image_pvs, self._image_grids, strict=True):
      media_items.append((pv, grid))

    if not media_items:
      return None, None

    for pv, grid in media_items:
      cache_key = self.feature_cache.key_for(pv, grid, model_tag=model_tag)
      cached = self.feature_cache.get(cache_key)
      if cached is not None:
        vis_i, ds_i = cached
      else:
        with _QWEN_VISION_CACHE_LOCK:
          key_lock = _QWEN_ENCODE_LOCKS.setdefault(cache_key, threading.Lock())
        with key_lock:
          cached = self.feature_cache.get(cache_key)
          if cached is not None:
            vis_i, ds_i = cached
          else:
            if use_cpu_device:
              with jax.default_device(jax.devices("cpu")[0]):
                vis_i, ds_i = tower.encode_patches(pv, grid, jit_fn=jit_fn)
            else:
              vis_i, ds_i = tower.encode_patches(pv, grid, jit_fn=jit_fn)
            vis_i = np.asarray(vis_i, dtype=np.float32)
            ds_i = [np.asarray(d, dtype=np.float32) for d in ds_i]
            self.feature_cache.put(cache_key, vis_i, ds_i)
      vis_chunks.append(vis_i)
      if ds_i:
        if not ds_chunks:
          ds_chunks = [[] for _ in range(len(ds_i))]
        for k_idx, d_arr in enumerate(ds_i):
          ds_chunks[k_idx].append(d_arr)

    visual_embeds = np.concatenate(vis_chunks, axis=0).astype(np.float32)
    deepstack_embeds = (
        np.stack(
            [np.concatenate(layer_chunks, axis=0) for layer_chunks in ds_chunks],
            axis=0,
        ).astype(np.float32)
        if ds_chunks
        else None
    )
    return visual_embeds, deepstack_embeds

  def _grid_arrays(self) -> tuple[np.ndarray | None, np.ndarray | None]:
    image_grid = (
        np.concatenate(self._image_grids, axis=0)
        if self._image_grids
        else None
    )
    video_grid = self._video_grid
    return image_grid, video_grid

  def get_rollout_media(
      self,
      *,
      prompt_payload: Any,
      tokenizer: Any,
      vision_encoder: Any = None,
      is_vllm: bool = False,
  ) -> dict[str, Any]:
    """Supplies vLLM `multi_modal_data` or JAX `visual_embeds` + 3D mRoPE."""
    if is_vllm:
      if self._video_frames is not None:
        vid_arr = np.stack(
            [
                np.asarray(f.convert("RGB"), dtype=np.uint8)
                for f in self._video_frames
            ],
            axis=0,
        )
        num_frames = int(vid_arr.shape[0])
        h, w = int(vid_arr.shape[1]), int(vid_arr.shape[2])
        # Encode exact decoded timestamps via virtual 100 Hz indices so vLLM's
        # `Qwen3VLProcessingInfo._calculate_timestamps` emits the exact
        # `<{ts:.1f} seconds>` tokens matching TimeLens ground-truth spans.
        fps_scale = 100.0
        if self._video_timestamps and len(self._video_timestamps) == num_frames:
          frame_indices = [
              max(0, int(round(float(ts) * fps_scale)))
              for ts in self._video_timestamps
          ]
          total_num_frames = max(num_frames, max(frame_indices) + 1)
          eff_fps = fps_scale
        else:
          frame_indices = list(range(num_frames))
          total_num_frames = num_frames
          eff_fps = float(self.video_fps)
        video_metadata = {
            "total_num_frames": total_num_frames,
            "fps": eff_fps,
            "width": w,
            "height": h,
            "duration": float(total_num_frames) / eff_fps,
            "video_backend": "opencv",
            "frames_indices": frame_indices,
            "do_sample_frames": False,
        }
        return {"videos": [(vid_arr, video_metadata)]}
      if self._pil_images:
        return {"images": list(self._pil_images)}
      return {}

    visual_embeds, deepstack_embeds = self._encode_all_media(vision_encoder)
    if isinstance(prompt_payload, str):
      prompt_ids = np.asarray(tokenizer.encode(prompt_payload), dtype=np.int32)
    else:
      prompt_ids = np.asarray(prompt_payload, dtype=np.int32).reshape(-1)
    image_grid, video_grid = self._grid_arrays()
    mrope_positions = self.processor.compute_positions(
        prompt_ids,
        image_grid_thw=image_grid,
        video_grid_thw=video_grid,
    )
    return {
        "visual_embeds": visual_embeds,
        "deepstack_embeds": deepstack_embeds,
        "mrope_positions": mrope_positions,
    }

  def finalize_visual_features(
      self,
      *,
      rl_traj: dict[str, Any],
      vision_encoder: Any = None,
      model_path: str | None = None,
  ) -> dict[str, Any]:
    """Attaches trainer-ready `(visual_embeds, deepstack_embeds, mrope_positions)`."""
    p_toks = np.asarray(rl_traj.get("prompt_tokens", ()), dtype=np.int32).ravel()
    p_len = rl_traj.get("prompt_length")
    if p_len is not None and int(p_len) < p_toks.size:
      p_toks = p_toks[-int(p_len) :]
    c_toks = np.asarray(
        rl_traj.get("conversation_tokens", ()), dtype=np.int32
    ).ravel()
    full_ids = np.concatenate([p_toks, c_toks], axis=0)
    # Trim any trailing cropped images whose observation was dropped by
    # MAX_CONTEXT_LIMIT_REACHED before being appended to conversation_tokens.
    if self._image_grids:
      img_pad_count = int(
          np.count_nonzero(full_ids == self.processor.image_token_id)
      )
      merge_sq = self.processor.spatial_merge_size**2
      used_imgs = 0
      tok_acc = 0
      for g in self._image_grids:
        t, h, w = [int(x) for x in np.asarray(g).reshape(-1)[:3]]
        n_tok = (t * h * w) // merge_sq
        if tok_acc + n_tok <= img_pad_count:
          tok_acc += n_tok
          used_imgs += 1
        else:
          break
      if used_imgs < len(self._image_grids):
        self._pil_images = self._pil_images[:used_imgs]
        self._image_pvs = self._image_pvs[:used_imgs]
        self._image_grids = self._image_grids[:used_imgs]
    visual_embeds, deepstack_embeds = self._encode_all_media(
        vision_encoder, fallback_model_path=model_path
    )
    image_grid, video_grid = self._grid_arrays()
    mrope_positions = self.processor.compute_positions(
        full_ids,
        image_grid_thw=image_grid,
        video_grid_thw=video_grid,
    )
    return {
        "visual_embeds": visual_embeds,
        "deepstack_embeds": deepstack_embeds,
        "mrope_positions": mrope_positions,
    }

  def _step_impl(self, action: str) -> base_environment.EnvStepResult:
    self._assistant_actions.append(action)
    if self.kind == "timelens":
      return base_environment.EnvStepResult(
          observation=None, reward=0.0, done=True, info={}
      )
    if self._crop_env is not None:
      observation = self._crop_env.step(action)
      if observation is not None:
        if observation.done:
          self._scored_terminal = True
          reward = geo3k.geometry_reward(
              "\n".join(self._assistant_actions), str(self.vision_task.answer)
          )
          return base_environment.EnvStepResult(
              observation=None, reward=reward, done=True, info={}
          )
        message = observation.feedback
        if observation.image is not None:
          if len(self._pil_images) >= self.max_images:
            self._crop_env.images.pop()
            return base_environment.EnvStepResult(
                observation="Image budget reached. Give your final answer.",
                reward=0.0,
                done=False,
                info={},
            )
          crop_im = self._prepare_pil_image(observation.image)
          pv, grid = self.processor.process_images([crop_im])
          self._pil_images.append(crop_im)
          self._image_pvs.append(pv)
          self._image_grids.append(grid)
          message += self._qwen_image_block(grid[0])
        return base_environment.EnvStepResult(
            observation=message, reward=0.0, done=False, info={}
        )
    self._scored_terminal = True
    return base_environment.EnvStepResult(
        observation=None,
        reward=geo3k.geometry_reward(
            "\n".join(self._assistant_actions), str(self.vision_task.answer)
        ),
        done=True,
        info={},
    )


@registry.register_env("vlm_audio_rl")
class AudioEnv(base_environment.BaseTaskEnv):
  """Single-turn AVQA audio RL environment for Gemma 4 (mirrors Miles AVQA)."""

  def __init__(
      self,
      *,
      task: avqa.AudioTask,
      sample_rate: int = 16000,
      max_audio_seconds: float = 30.0,
      max_steps: int = 1,
      group_index: int = 0,
      num_generations: int = 1,
      policy_version: int = 0,
      **extra_kwargs: Any,
  ):
    super().__init__(
        task={"task_id": task.task_id, "kind": "avqa"},
        max_steps=int(max_steps),
        group_index=group_index,
        num_generations=num_generations,
        policy_version=policy_version,
        **extra_kwargs,
    )
    self.audio_task = task
    self.sample_rate = int(sample_rate)
    self.max_audio_samples = int(round(float(max_audio_seconds) * self.sample_rate))
    self._audios: list[np.ndarray] = []

  def _initial_observation(self) -> str:
    self._audios = [
        avqa.load_wav_16khz_mono(p, target_sr=self.sample_rate)[
            : self.max_audio_samples
        ]
        for p in self.audio_task.audio_paths
    ]
    prompt = self.audio_task.prompt
    markers = len(_AUDIO_MARKER.findall(prompt))
    if markers == 0:
      return "<|audio|>" * len(self._audios) + prompt
    if markers != len(self._audios):
      raise ValueError(
          f"AVQA prompt has {markers} audio markers for {len(self._audios)} clips."
      )
    return _AUDIO_MARKER.sub("<|audio|>", prompt)

  def get_rollout_audios(self) -> list[np.ndarray]:
    return list(self._audios)

  def _step_impl(self, action: str) -> base_environment.EnvStepResult:
    meta = dict(self.audio_task.metadata)
    if self.audio_task.choices:
      meta.setdefault("choices", list(self.audio_task.choices))
    reward = avqa.avqa_reward(action, self.audio_task.label, metadata=meta)
    return base_environment.EnvStepResult(
        observation=None, reward=reward, done=True, info={}
    )


@registry.register_agent("vlm_rl")
class VisionAgent(model_agent.ModelAgent):
  """Records each response and incorporates the environment's next observation."""

  def _init_messages(self, system_prompt: str) -> None:
    self._messages = (
        [{"role": "system", "content": system_prompt}] if system_prompt else []
    )


def create_dataset(
    *,
    path: str,
    kind: str,
    split: str = "train",
    eval_path: str | None = None,
    shuffle: bool = True,
    seed: int = 42,
    limit: int | None = None,
) -> grain.MapDataset:
  """Loads the same Parquet schema used by Miles for train or held-out eval."""
  if split not in ("train", "eval") or kind not in _TASKS:
    raise ValueError(
        "Set kind to a known VLM task and split to 'train' or 'eval'."
    )
  resolved_path = eval_path if split == "eval" and eval_path else path
  if kind == "avqa":
    audio_rows = avqa.load_avqa_jsonl(resolved_path, limit=limit)
    records = [
        {
            "prompt": task.prompt,
            "metadata": {
                "env_config": {"task": task},
                "example_id": task.task_id,
            },
        }
        for task in audio_rows
    ]
    dataset = grain.MapDataset.source(records)
    return (
        dataset.shuffle(seed=seed) if (shuffle and split == "train") else dataset
    )
  rows = (
      data.load_timelens(resolved_path, limit=limit)
      if kind == "timelens"
      else data.load_geo3k(
          resolved_path, multi_turn=kind == "geo3k-multi", limit=limit
      )
  )
  records = []
  for task in rows:
    metadata = {
        "env_config": {"task": task, "kind": kind},
        "example_id": task.task_id,
    }
    if kind == "timelens":
      metadata["span"] = task.answer
    records.append({"prompt": task.prompt, "metadata": metadata})
  dataset = grain.MapDataset.source(records)
  return dataset.shuffle(seed=seed) if (shuffle and split == "train") else dataset
