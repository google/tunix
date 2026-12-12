# Copyright 2026 Google LLC
# Parts adapted from Miles (Copyright 2025-2026 RadixArk, Inc.).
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

"""Prepare the documented Miles TimeLens train and Charades eval Parquets."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import pyarrow as pa
from pyarrow import parquet

_PROMPT = (
    "<video>Please find the visual event described by the sentence '{}',"
    " determining its starting and ending times. The format should be: 'The"
    " event happens in <start time> - <end time> seconds'."
)
_DURATION_UPPERS = (*range(30, 241, 30), float("inf"))
_TRAIN_SIZE = 2500
_EVAL_SIZE = 600


def _example(query: str, span: list[float], video: Path) -> dict:
  return {
      "query": " ".join(query.split()).strip("."),
      "span": span,
      "video": str(video.resolve()),
  }


def _valid_training_rows(filter_file: Path) -> list[dict]:
  result = []
  with filter_file.open(encoding="utf-8") as stream:
    for line in stream:
      row = json.loads(line)
      spans = row["span"]
      if (
          not spans
          or len(row["query"].split(" ")) > 200
          or not 5 <= row["duration"] <= 500
      ):
        continue
      spans = spans if isinstance(spans[0], list) else [spans]
      if any(0 <= start <= end <= row["duration"] for start, end in spans):
        result.append({**row, "span": spans[0]})
  return result


def _sample_training_rows(rows: list[dict]) -> list[dict]:
  indices_by_duration = [[] for _ in _DURATION_UPPERS]
  for index, row in enumerate(rows):
    bucket = int(
        np.searchsorted(_DURATION_UPPERS, row["duration"], side="left")
    )
    indices_by_duration[bucket].append(index)
  rng = np.random.default_rng(42)
  selected = []
  for indices in indices_by_duration:
    if not indices:
      continue
    ious = np.array([rows[index]["iou"] for index in indices], dtype=np.float64)
    counts, edges = np.histogram(ious, bins=20, range=(0, 1))
    bins = np.clip(np.digitize(ious, bins=edges), 1, 20) - 1
    weights = np.exp(-0.5 * ((ious - 0.05) / 0.2) ** 2) / (counts[bins] + 1e-6)
    selected.extend(
        rng.choice(
            indices,
            size=min(_TRAIN_SIZE // len(_DURATION_UPPERS), len(indices)),
            replace=False,
            p=weights / weights.sum(),
        ).tolist()
    )
  return [rows[index] for index in sorted(selected)]


def _train_rows(root: Path) -> list[dict]:
  filters = sorted((root / "filter-data").glob("*/gemini_refined_data.jsonl"))
  if len(filters) != 1:
    raise ValueError(
        "Expected one filter-data/*/gemini_refined_data.jsonl file."
    )
  rows = _sample_training_rows(_valid_training_rows(filters[0]))
  return [
      _example(
          row["query"],
          row["span"],
          root / row["video_path"].removeprefix("data/"),
      )
      for row in rows
  ]


def _eval_rows(root: Path) -> list[dict]:
  benchmark = root / "TimeLens-Bench"
  data = json.loads(
      (benchmark / "charades-timelens.json").read_text(encoding="utf-8")
  )
  rows = [
      _example(
          query, span, benchmark / "videos" / "charades" / f"{video_id}.mp4"
      )
      for video_id, source in data.items()
      for query, span in zip(source["queries"], source["spans"], strict=True)
  ]
  random.Random(0).shuffle(rows)
  return rows[:_EVAL_SIZE]


def _write(rows: list[dict], destination: Path) -> None:
  parquet.write_table(
      pa.table({
          "problem": [_PROMPT.format(row["query"]) for row in rows],
          "videos": [[row["video"]] for row in rows],
          "label": [json.dumps({"span": row["span"]}) for row in rows],
      }),
      destination,
  )


def prepare(root: Path) -> tuple[Path, Path]:
  """Build train and held-out eval Parquet within a prepared data directory."""
  train, evaluation = _train_rows(root), _eval_rows(root)
  if not train or not evaluation:
    raise ValueError(
        "TimeLens training and evaluation require nonempty datasets."
    )
  for row in [*train, *evaluation]:
    if not Path(row["video"]).is_file():
      raise FileNotFoundError(
          f"Missing extracted TimeLens video: {row['video']}"
      )
  train_path = root / "timelens_grpo_train.parquet"
  eval_path = root / "timelens_bench_charades_600.parquet"
  _write(train, train_path)
  _write(evaluation, eval_path)
  return train_path, eval_path


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  for path in prepare(parser.parse_args().root):
    print(path)


if __name__ == "__main__":
  main()
