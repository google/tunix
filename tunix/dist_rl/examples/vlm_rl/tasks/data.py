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

"""Read GEO3K and TimeLens rows while keeping targets out of model prompts."""

from __future__ import annotations

import base64
from collections.abc import Iterator, Mapping
import dataclasses
import io
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

ImageSource = str | Path | bytes | Mapping[str, Any] | Image.Image


@dataclasses.dataclass(frozen=True)
class VisionTask:
  task_id: str
  prompt: str | list[dict[str, Any]]
  answer: str | tuple[float, float]
  images: tuple[ImageSource, ...] = ()
  videos: tuple[Path, ...] = ()


def open_image(source: ImageSource, *, root: Path | None = None) -> Image.Image:
  """Decode a local, GCS, inline, MediaRef, or HF image reference as RGB."""
  if isinstance(source, Image.Image):
    return source.convert("RGB")
  if hasattr(source, "uri") and hasattr(source, "sha256"):
    from etils import epath  # pylint: disable=g-import-not-at-top
    import hashlib  # pylint: disable=g-import-not-at-top

    raw = epath.Path(source.uri).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
      raise ValueError(f"MediaRef checksum mismatch for {source.uri}.")
    return open_image(raw)
  if isinstance(source, Mapping):
    data = source.get("bytes")
    if data is not None:
      return open_image(bytes(data))
    source = source.get("path")
  if isinstance(source, str) and source.startswith("gs://"):
    from etils import epath  # pylint: disable=g-import-not-at-top

    return open_image(epath.Path(source).read_bytes())
  if isinstance(source, str) and source.startswith("data:"):
    header, separator, data = source.partition(",")
    if (
        not separator
        or not header.startswith("data:image/")
        or not header.endswith(";base64")
    ):
      raise ValueError("GEO3K images require a base64 image data URI.")
    source = base64.b64decode(data, validate=True)
  if isinstance(source, bytes):
    handle = io.BytesIO(source)
  elif isinstance(source, (str, Path)):
    handle = (root or Path.cwd()) / Path(source)
  else:
    raise ValueError("Expected image bytes, a data URI, or a local file path.")
  with Image.open(handle) as image:
    return image.convert("RGB")


def _rows(
    path: Path, columns: tuple[str, ...], limit: int | None
) -> Iterator[dict[str, Any]]:
  from pyarrow import parquet  # pylint: disable=g-import-not-at-top

  if limit is not None and limit <= 0:
    raise ValueError("A dataset limit must be positive.")
  reader = parquet.ParquetFile(path)
  missing = set(columns).difference(reader.schema_arrow.names)
  if missing:
    raise ValueError(
        f"Missing required dataset columns in {path}: {sorted(missing)}"
    )
  batch_size = min(limit or 128, 128)
  remaining = limit
  for batch in reader.iter_batches(batch_size=batch_size, columns=columns):
    data = batch.to_pylist()
    yield from data[:remaining]
    if remaining is not None:
      remaining -= len(data)
      if remaining <= 0:
        return


def _resolve_image(source: ImageSource, root: Path) -> ImageSource:
  if isinstance(source, str) and not source.startswith("data:"):
    return root / source
  if isinstance(source, Mapping) and source.get("bytes") is None:
    return root / source["path"]
  return source


def load_geo3k(
    path: str | Path, *, multi_turn: bool = False, limit: int | None = None
) -> list[VisionTask]:
  """Load Miles' single-turn or processed multi-turn geometry Parquet."""
  path = Path(path).resolve()
  prefix = "geo3k-multi" if multi_turn else "geo3k"
  tasks = []
  for index, row in enumerate(
      _rows(path, ("problem", "answer", "images"), limit)
  ):
    if not row["images"] or row["answer"] is None:
      raise ValueError(f"GEO3K row {index} is missing its image or answer.")
    tasks.append(
        VisionTask(
            task_id=f"{prefix}:{index}",
            prompt=row["problem"],
            answer=str(row["answer"]),
            images=tuple(
                _resolve_image(item, path.parent) for item in row["images"]
            ),
        )
    )
  return tasks


def load_timelens(
    path: str | Path, *, limit: int | None = None
) -> list[VisionTask]:
  """Load TimeLens Parquet produced by the reference-compatible data prep."""
  path = Path(path).resolve()
  tasks = []
  for index, row in enumerate(
      _rows(path, ("problem", "label", "videos"), limit)
  ):
    label = (
        json.loads(row["label"])
        if isinstance(row["label"], str)
        else row["label"]
    )
    start, end = map(float, label["span"])
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
      raise ValueError(
          f"TimeLens row {index} has an invalid ground-truth span."
      )
    if len(row["videos"] or ()) != 1:
      raise ValueError(f"TimeLens row {index} must specify exactly one video.")
    tasks.append(
        VisionTask(
            task_id=f"timelens:{index}",
            prompt=row["problem"],
            answer=(start, end),
            videos=(path.parent / row["videos"][0],),
        )
    )
  return tasks
