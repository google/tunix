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

"""GEO3K binary math reward and bounded image/answer tools."""

from collections.abc import Sequence
import dataclasses
import json
import re

from PIL import Image
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.utils import math_utils

_TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_SCORE_TOOLS = {"calc_score", "calc_geo3k_reward"}
_SYMBOLIC_TOKEN = re.compile(r"[a-zA-Z]+|[^0-9+\-*/^.,\s$%°=(){}\[\]|\\]")
_MATH_WORDS = {
    "frac",
    "tfrac",
    "dfrac",
    "sqrt",
    "cdot",
    "times",
    "div",
    "left",
    "right",
    "pi",
}
_CROP_INSTRUCTION = (
    ' To inspect a region, call <tool_call>{"name":"crop_image",'
    '"arguments":{"image_index":0,"bbox":[left,top,right,bottom]}}</tool_call>.'
    " The box uses pixel coordinates within the selected image; the crop is"
    " returned as a new observation. Give the final answer in \\boxed{}."
)


def _allows_symbolic_answer(answer: str) -> bool:
  # The shared symbolic parser evaluates expressions. Restrict candidate
  # answers to short math expressions before forwarding model-generated text.
  return len(answer) <= 256 and all(
      token in _MATH_WORDS
      or (len(token) == 1 and token.isascii() and token.isalpha())
      for token in _SYMBOLIC_TOKEN.findall(answer)
  )


def geometry_reward(response: str, answer: str) -> float:
  """Compare the last boxed answer to the reference using the math grader."""
  prediction = math_utils.extract_answer(response)
  reference = (
      math_utils.extract_answer(answer) if "\\boxed" in answer else answer
  )
  if not prediction or not reference:
    return 0.0
  if math_utils.mathd_normalize_answer(
      prediction
  ) == math_utils.mathd_normalize_answer(reference):
    return 1.0
  if _allows_symbolic_answer(prediction) and _allows_symbolic_answer(reference):
    return float(math_utils.grade_answer_sympy(prediction, reference))
  return 0.0


def geo3k_prompt_text(task: data.VisionTask, *, crop: bool = False) -> str:
  """Preserve the released prompt and add the optional crop instructions."""
  prompt = task.prompt
  if isinstance(prompt, list):
    parts = []
    for message in prompt:
      if message["role"] not in {"user", "system"}:
        raise ValueError(
            "GEO3K task prompts may contain only user or system messages."
        )
      content = message["content"]
      if isinstance(content, str):
        parts.append(content)
      else:
        parts.extend(
            part["text"] if part["type"] == "text" else "<image>"
            for part in content
        )
    prompt = "\n".join(parts)
  return prompt + _CROP_INSTRUCTION if crop else prompt


@dataclasses.dataclass(frozen=True)
class CropObservation:
  feedback: str
  image: Image.Image | None = None
  done: bool = False


class Geo3kCropEnvironment:
  """Execute GEO3K's answer checker and provide optional image crop feedback.

  The answer check follows Miles' ``env_geo3k.py`` (Apache-2.0, RadixArk).
  The crop tool only uses source images and bounded boxes. The environment
  returns observations; the collector masks them and grades final answers.
  """

  def __init__(
      self,
      images: Sequence[data.ImageSource],
      ground_truth: str,
      max_turns: int = 3,
      *,
      allow_crop: bool = True,
  ):
    if max_turns < 1:
      raise ValueError("max_turns must be positive.")
    self.images = [data.open_image(image) for image in images]
    self.ground_truth = ground_truth
    self.max_turns = max_turns
    self.allow_crop = allow_crop
    self.turn = 0
    self.last_tool_score: float | None = None

  def step(self, response: str) -> CropObservation | None:
    """Process the last tagged tool call, or return None for a final answer."""
    if self.turn >= self.max_turns:
      raise ValueError("GEO3K episode exceeded its turn limit.")
    self.turn += 1
    done = self.turn == self.max_turns
    calls = _TOOL.findall(response)
    if not calls:
      return None
    try:
      name, arguments = _parse_tool(calls[-1])
      if name in _SCORE_TOOLS:
        return CropObservation(self._score(arguments), done=done)
      if name == "crop_image" and self.allow_crop:
        return self._crop(arguments, done=done)
    except ValueError as exc:
      return CropObservation(str(exc), done=done)
    return CropObservation("Unsupported GEO3K tool.", done=done)

  def _score(self, arguments: dict) -> str:
    raw_answer = arguments.get("answer")
    if (
        not isinstance(raw_answer, (str, float, int))
        or not str(raw_answer).strip()
    ):
      raise ValueError("Call calc_score with a nonempty answer argument.")
    answer = str(raw_answer).strip()
    boxed_answer = answer if "\\boxed" in answer else f"\\boxed{{{answer}}}"
    self.last_tool_score = geometry_reward(boxed_answer, self.ground_truth)
    if self.last_tool_score == 1.0:
      return (
          f"calc_score result: 1.0. Parsed answer '{answer}' matches the"
          " reference. You can now stop reasoning and provide the final"
          " solution in \\boxed{}."
      )
    feedback = (
        f"calc_score result: 0.0. Parsed answer '{answer}' does not match the"
        " reference."
    )
    if self.turn >= self.max_turns - 1:
      return (
          feedback
          + " Give your final answer in \\boxed{} and do not call another tool."
      )
    return feedback + " Try a different reasoning approach."

  def _crop(self, arguments: dict, *, done: bool) -> CropObservation:
    index = arguments.get("image_index", 0)
    box = arguments.get("bbox")
    if type(index) is not int or not 0 <= index < len(self.images):
      raise ValueError("crop_image requires a valid image_index.")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(v) is not int for v in box)
    ):
      raise ValueError("crop_image requires four integer bbox coordinates.")
    left, top, right, bottom = box
    image = self.images[index]
    if not (
        0 <= left < right <= image.width and 0 <= top < bottom <= image.height
    ):
      raise ValueError("crop_image bbox must fit within the source image.")
    if done:
      return CropObservation(
          "Turn limit reached before returning the crop.",
          image=None,
          done=True,
      )
    crop = image.crop((left, top, right, bottom))
    self.images.append(crop)
    feedback = f"Image {len(self.images) - 1}: crop of image {index} at {box}."
    return CropObservation(feedback, image=crop, done=False)


def _parse_tool(value: str) -> tuple[str, dict]:
  try:
    call = json.loads(value)
    if isinstance(call, dict) and "function" in call and "name" not in call:
      call = call["function"]
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
      raise ValueError
    arguments = call.get("arguments", {})
    if isinstance(arguments, str):
      arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
      raise ValueError
  except ValueError as exc:
    raise ValueError(
        "Expected a valid JSON object inside <tool_call> tags."
    ) from exc
  return call["name"], arguments
