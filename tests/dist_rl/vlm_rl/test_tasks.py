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

"""Recipe task tests for image observations and training/eval rewards."""

import base64
import io
import json

from PIL import Image
import pyarrow as pa
from pyarrow import parquet
import pytest
from tunix.dist_rl.examples.vlm_rl import tasks
from tunix.dist_rl.examples.vlm_rl.tasks import prepare_timelens


def test_geo3k_loads_released_media_and_keeps_answer_out_of_prompt(tmp_path):
  image = Image.new("RGB", (4, 3), color="red")
  stream = io.BytesIO()
  image.save(stream, format="PNG")
  inline = (
      "data:image/None;base64," + base64.b64encode(stream.getvalue()).decode()
  )
  path = tmp_path / "train.parquet"
  parquet.write_table(
      pa.table({
          "problem": ["<image>Find x", "Second prompt"],
          "answer": ["1234", "5678"],
          "images": [[inline], [inline]],
      }),
      path,
  )

  (task,) = tasks.load_geo3k(path, limit=1)
  assert tasks.geo3k_prompt_text(task) == "<image>Find x"
  assert task.answer == "1234"
  assert tasks.open_image(task.images[0]).getpixel((1, 1)) == (255, 0, 0)


def test_geometry_reward_uses_the_final_boxed_answer():
  assert tasks.geometry_reward(r"First \boxed{1}, then \boxed{42}", "42") == 1.0
  assert tasks.geometry_reward(r"\boxed{\sqrt{12}}", r"2\sqrt{3}") == 1.0
  assert tasks.geometry_reward("The answer is 42", "42") == 0.0
  assert tasks.geometry_reward(r"\boxed{41}", "42") == 0.0


def test_crop_returns_exact_pixels_then_score_tool_and_final_answer():
  image = Image.new("RGB", (4, 3))
  image.putpixel((2, 1), (7, 8, 9))
  env = tasks.Geo3kCropEnvironment([image], ground_truth="42")
  result = env.step(
      '<tool_call>{"name":"crop_image","arguments":{"bbox":[1,1,4,3]}}</tool_call>'
  )
  assert result.image.size == (3, 2)
  assert result.image.getpixel((1, 0)) == (7, 8, 9)
  assert not result.done

  result = env.step(
      '<tool_call>{"name":"calc_geo3k_reward","arguments":{"answer":"42"}}</tool_call>'
  )
  assert result.image is None
  assert "matches the reference" in result.feedback
  assert env.last_tool_score == 1.0
  assert env.step(r"\boxed{42}") is None
  with pytest.raises(ValueError, match="turn limit"):
    env.step(r"\boxed{42}")


def test_crop_rejects_invalid_boxes_and_is_optional():
  image = Image.new("RGB", (4, 3))
  box = '<tool_call>{"name":"crop_image","arguments":{"bbox":[-1,0,4,3]}}</tool_call>'
  crop_env = tasks.Geo3kCropEnvironment([image], "42", max_turns=1)
  failure = crop_env.step(box)
  assert failure.done
  assert failure.image is None
  assert "fit within" in failure.feedback
  scoring_env = tasks.Geo3kCropEnvironment([image], "42", allow_crop=False)
  assert "Unsupported" in scoring_env.step(box).feedback


def test_timelens_scores_first_prediction_and_masks_truncation_only_in_training():
  response = (
      "<think>1.0 - 2.0</think><answer>00:10 - 00:20, then 00:15 -"
      " 00:25.</answer>"
  )
  target = (15.0, 25.0)
  assert tasks.temporal_reward(response, target) == pytest.approx(1 / 3)
  assert tasks.temporal_reward(response, target, truncated=True) == 0.0
  assert tasks.temporal_reward("The event is 15 to 25 seconds", target) == 1.0
  assert (
      tasks.temporal_reward(
          "First 25 - 15 seconds, then 15 - 25 seconds", target
      )
      == 0.0
  )
  assert tasks.temporal_reward("No time span", target) == 0.0


def test_timelens_preparation_writes_source_spans_and_disjoint_eval(tmp_path):
  train_video = (
      tmp_path / "TimeLens-100K" / "videos" / "activitynet" / "train.mp4"
  )
  train_video.parent.mkdir(parents=True)
  train_video.touch()
  filters = tmp_path / "filter-data" / "source" / "gemini_refined_data.jsonl"
  filters.parent.mkdir(parents=True)
  valid = {
      "query": "An event happens.",
      "duration": 30,
      "span": [[10, 20]],
      "iou": 0.1,
      "video_path": f"data/{train_video.relative_to(tmp_path)}",
  }
  filters.write_text(
      json.dumps(valid) + "\n" + json.dumps({**valid, "duration": 3}) + "\n"
  )
  bench = tmp_path / "TimeLens-Bench"
  eval_video = bench / "videos" / "charades" / "eval.mp4"
  eval_video.parent.mkdir(parents=True)
  eval_video.touch()
  (bench / "charades-timelens.json").write_text(
      json.dumps({
          "eval": {"queries": ["A different event."], "spans": [[2, 4]]},
      })
  )

  train, evaluation = prepare_timelens.prepare(tmp_path)
  (train_item,) = tasks.load_timelens(train)
  (eval_item,) = tasks.load_timelens(evaluation)
  assert train_item.videos == (train_video,)
  assert train_item.answer == (10.0, 20.0)
  assert train_item.prompt.startswith("<video>")
  assert eval_item.videos == (eval_video,)
  assert eval_item.answer == (2.0, 4.0)
