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

"""Content-addressed media references and background materialization.

Mirrors Miles' `media_refs.py` + `token_space_media_process.py` pattern on
TPU/K8s: workers write media once to a shared local directory or `gs://` prefix
by content SHA-256 and pass lightweight `MediaRef` handles over gRPC, while
trainer/rollout workers materialize pixel tensors concurrently via a
`ThreadPoolExecutor` with a bounded LRU cache.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Sequence
from concurrent import futures
import dataclasses
import hashlib
import io
import threading
from typing import Any, Literal

from etils import epath
import numpy as np
from PIL import Image

MediaModality = Literal["image", "video", "audio"]


@dataclasses.dataclass(frozen=True)
class MediaRef:
  """Compact content-addressed pointer to shared multimodal bytes."""

  sha256: str
  uri: str
  modality: MediaModality = "image"
  mime: str = "image/png"
  shape: tuple[int, ...] | None = None


def encode_image_png(
    image: Image.Image | np.ndarray,
    *,
    normalize: Literal["auto", "gemma", "unit", "uint8"] = "auto",
) -> bytes:
  """Encodes a PIL image or uint8/float32 HWC array to lossless PNG."""
  if isinstance(image, np.ndarray):
    arr = image
    if arr.dtype != np.uint8:
      mode = normalize
      if mode == "auto":
        if arr.size and float(np.min(arr)) < 0.0:
          mode = "gemma"
        elif arr.size and float(np.max(arr)) <= 1.0:
          mode = "unit"
        else:
          mode = "uint8"
      if mode == "gemma":
        arr = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
      elif mode == "unit":
        arr = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
      else:
        arr = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
    pil_img = Image.fromarray(arr).convert("RGB")
  else:
    pil_img = image.convert("RGB")
  buf = io.BytesIO()
  pil_img.save(buf, format="PNG")
  return buf.getvalue()


def decode_image_bytes(raw: bytes) -> Image.Image:
  with Image.open(io.BytesIO(raw)) as im:
    return im.convert("RGB")


def compress_pixel_batch(
    pixels: np.ndarray,
    *,
    normalize: Literal["gemma", "unit"] = "gemma",
) -> list[bytes]:
  """Compresses a `[N, H, W, 3]` float32 pixel tensor to PNG bytes (~50-200x smaller)."""
  arr = np.asarray(pixels)
  if arr.ndim != 4 or arr.shape[-1] != 3:
    raise ValueError(f"Expected [N, H, W, 3] pixels, got shape {arr.shape}.")
  return [
      encode_image_png(arr[i], normalize=normalize) for i in range(arr.shape[0])
  ]


def decompress_pixel_batch(
    encoded: Sequence[bytes],
    *,
    normalize: Literal["gemma", "unit"] = "gemma",
) -> np.ndarray:
  """Decompresses PNG bytes back into a `[N, H, W, 3]` float32 tensor."""
  frames = []
  for raw in encoded:
    arr = np.asarray(decode_image_bytes(raw), dtype=np.float32)
    if normalize == "gemma":
      arr = arr / 127.5 - 1.0
    else:
      arr = arr / 255.0
    frames.append(arr)
  return np.stack(frames, axis=0)


class MediaRefStore:
  """Content-addressed shared store (local dir or `gs://`) with LRU cache."""

  def __init__(
      self,
      root: str | epath.PathLike,
      *,
      cache_size: int = 256,
      max_workers: int = 4,
  ):
    self._root = epath.Path(root)
    if not str(self._root).startswith("gs://"):
      self._root.mkdir(parents=True, exist_ok=True)
    self._cache_size = max(1, int(cache_size))
    self._lock = threading.Lock()
    self._cache: collections.OrderedDict[str, bytes] = collections.OrderedDict()
    self._executor = futures.ThreadPoolExecutor(
        max_workers=max(1, int(max_workers)),
        thread_name_prefix="vlm_media_refs",
    )

  def close(self) -> None:
    self._executor.shutdown(wait=False)

  def _cache_get(self, key: str) -> bytes | None:
    with self._lock:
      val = self._cache.get(key)
      if val is not None:
        self._cache.move_to_end(key)
      return val

  def _cache_put(self, key: str, value: bytes) -> None:
    with self._lock:
      self._cache[key] = value
      self._cache.move_to_end(key)
      while len(self._cache) > self._cache_size:
        self._cache.popitem(last=False)

  def put_bytes(
      self,
      raw: bytes,
      *,
      modality: MediaModality = "image",
      ext: str = ".png",
      mime: str = "image/png",
      shape: tuple[int, ...] | None = None,
  ) -> MediaRef:
    """Stores raw bytes by SHA-256 (deduplicating identical blobs)."""
    digest = hashlib.sha256(raw).hexdigest()
    subdir = self._root / digest[:2]
    target = subdir / f"{digest}{ext}"
    if not target.exists():
      if not str(subdir).startswith("gs://"):
        subdir.mkdir(parents=True, exist_ok=True)
      target.write_bytes(raw)
    self._cache_put(digest, raw)
    return MediaRef(
        sha256=digest,
        uri=str(target),
        modality=modality,
        mime=mime,
        shape=shape,
    )

  def put_image(self, image: Image.Image | np.ndarray) -> MediaRef:
    raw = encode_image_png(image)
    shape = (
        tuple(image.shape)
        if isinstance(image, np.ndarray)
        else (image.height, image.width, 3)
    )
    return self.put_bytes(
        raw, modality="image", ext=".png", mime="image/png", shape=shape
    )

  def get_bytes(self, ref: MediaRef) -> bytes:
    cached = self._cache_get(ref.sha256)
    if cached is not None:
      return cached
    raw = epath.Path(ref.uri).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != ref.sha256:
      raise ValueError(
          f"MediaRef digest mismatch for {ref.uri}: expected {ref.sha256}, "
          f"got {actual}."
      )
    self._cache_put(ref.sha256, raw)
    return raw

  def load_image(self, ref: MediaRef) -> Image.Image:
    return decode_image_bytes(self.get_bytes(ref))

  def load_images_parallel(
      self, refs: Iterable[MediaRef]
  ) -> list[Image.Image]:
    """Materializes multiple image references concurrently on background threads."""
    ref_list = list(refs)
    if len(ref_list) <= 1:
      return [self.load_image(ref) for ref in ref_list]
    return list(self._executor.map(self.load_image, ref_list))

  def prefetch_async(self, refs: Iterable[MediaRef]) -> list[futures.Future[Any]]:
    """Schedules background prefetch into the in-process LRU cache."""
    return [self._executor.submit(self.get_bytes, ref) for ref in refs]
