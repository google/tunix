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

"""Task registrations for the native Tunix Gemma 3 / Gemma 4 VLM & Audio RL recipes."""

import math
from pathlib import Path
import re
from typing import Any

import grain
import numpy as np
from tunix.dist_rl.common import registry
from tunix.dist_rl.examples.vlm_rl.tasks import avqa
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.examples.vlm_rl.tasks import geo3k
from tunix.generate import gemma3_vision_tokenizer
from tunix.models.gemma3 import vision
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
  import av  # pylint: disable=g-import-not-at-top

  if fps is not None and (not math.isfinite(fps) or fps <= 0):
    raise ValueError(f"fps must be positive and finite, got {fps!r}.")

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

  def _initial_observation(self) -> str:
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
    if self.kind == "timelens":
      # TimeLens uses a reward function after the sampler reports truncation.
      return base_environment.EnvStepResult(
          observation=None, reward=0.0, done=True, info={}
      )
    if self._crop_env is not None:
      observation = self._crop_env.step(action)
      if observation is not None:
        if observation.done:
          # Grade any final \boxed{} present on the terminal turn so responses
          # that include both a tool call and a final answer match Miles' math
          # grader instead of silently scoring 0.0.
          reward = geo3k.geometry_reward(action, str(self.vision_task.answer))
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
    return base_environment.EnvStepResult(
        observation=None,
        reward=geo3k.geometry_reward(action, str(self.vision_task.answer)),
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
    self._audios: list[np.ndarray] = []

  def _initial_observation(self) -> str:
    self._audios = [
        avqa.load_wav_16khz_mono(p, target_sr=self.sample_rate)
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
