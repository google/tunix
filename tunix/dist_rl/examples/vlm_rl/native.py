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

"""Task registrations for the native Tunix Gemma 3 VLM recipes."""

import math
from pathlib import Path
import re

import grain
import numpy as np
from tunix.dist_rl.common import registry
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
_TASKS = frozenset({"geo3k", "geo3k-multi", "timelens"})


def _image_prompt(prompt: str, count: int) -> str:
  markers = len(_IMAGE_MARKER.findall(prompt))
  if not markers:
    return _IMAGE_BLOCK * count + prompt
  if markers != count:
    raise ValueError(f"Prompt has {markers} image markers for {count} images.")
  return _IMAGE_MARKER.sub(lambda _: _IMAGE_BLOCK, prompt)


def _video_frames(
    path: Path, count: int
) -> tuple[list[np.ndarray], list[float]]:
  """Decode a fixed number of timestamped frames for the Gemma image encoder."""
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
    targets = np.linspace(0, duration, count + 2)[1:-1]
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
      while len(frames) < count and stamp >= targets[len(frames)]:
        frames.append(rgb)
        times.append(stamp)
      if len(frames) == count:
        return frames, times
  raise ValueError(f"Video {path} ended before all {count} sample times.")


@registry.register_env("vlm_rl")
class VisionEnv(base_environment.BaseEnv):
  """Keeps Gemma image tensors in the order of the episode's placeholders."""

  def __init__(
      self,
      *,
      task: data.VisionTask,
      kind: str,
      max_images: int,
      crop: bool = False,
      group_index: int = 0,
      num_generations: int = 1,
      policy_version: int = 0,
  ):
    del group_index, num_generations, policy_version  # Worker lineage metadata.
    super().__init__()
    if kind not in _TASKS or max_images < 1:
      raise ValueError(
          "VisionEnv requires a known task kind and max_images >= 1."
      )
    self.task = task
    self.kind = kind
    self.max_images = max_images
    self.crop = crop
    self.processor = image_processor.ImageProcessor(_VISION)
    self._images: list[np.ndarray] = []
    self._crop_env = None

  def reset(self) -> tuple[str, dict]:
    if self.kind == "timelens":
      frames, times = _video_frames(self.task.videos[0], self.max_images)
      self._images = [
          self.processor.preprocess_image(frame) for frame in frames
      ]
      panels = "".join(
          f"Frame at {stamp:.2f} seconds:{_IMAGE_BLOCK}" for stamp in times
      )
      return panels + str(self.task.prompt).removeprefix("<video>"), {}

    images = [data.open_image(source) for source in self.task.images]
    if not 0 < len(images) <= self.max_images:
      raise ValueError("GEO3K images exceed the configured image bucket.")
    self._images = [
        self.processor.preprocess_image(np.asarray(im)) for im in images
    ]
    if self.kind == "geo3k-multi":
      self._crop_env = geo3k.Geo3kCropEnvironment(
          images, str(self.task.answer), max_turns=3, allow_crop=self.crop
      )
    question = geo3k.geo3k_prompt_text(self.task, crop=self.crop)
    if self.crop:
      dimensions = ", ".join(
          f"image {index}: {im.width}x{im.height} pixels"
          for index, im in enumerate(images)
      )
      question = f"{question}\n{dimensions}."
    return _image_prompt(question, len(images)), {}

  def get_rollout_images(self) -> np.ndarray:
    return np.stack(self._images)

  def step(self, action: str) -> tuple[str | None, float, bool, dict]:
    if self.kind == "timelens":
      # TimeLens uses a reward function after the sampler reports truncation.
      return None, 0.0, True, {}
    if self._crop_env is not None:
      observation = self._crop_env.step(action)
      if observation is not None:
        if observation.done:
          # A terminal tool reply was never seen by the student.
          return None, 0.0, True, {}
        message = observation.feedback
        if observation.image is not None:
          if len(self._images) == self.max_images:
            self._crop_env.images.pop()
            return (
                "Image budget reached. Give your final answer.",
                0.0,
                False,
                {},
            )
          self._images.append(
              self.processor.preprocess_image(np.asarray(observation.image))
          )
          message += _IMAGE_BLOCK
        return message, 0.0, False, {}
    return None, geo3k.geometry_reward(action, str(self.task.answer)), True, {}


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
    shuffle: bool = True,
    seed: int = 42,
    limit: int | None = None,
) -> grain.MapDataset:
  """Loads the same Parquet schema used by Miles and passes media refs to workers."""
  if split != "train" or kind not in _TASKS:
    raise ValueError("Set kind and point path at the training Parquet.")
  rows = (
      data.load_timelens(path, limit=limit)
      if kind == "timelens"
      else data.load_geo3k(path, multi_turn=kind == "geo3k-multi", limit=limit)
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
  return dataset.shuffle(seed=seed) if shuffle else dataset
