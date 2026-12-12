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

"""Prepare AVQA audio dataset matching Miles `examples/avqa_audio/prepare_avqa_audio.py`.

Reads `Joysw909/AVQA` (`train_r1aqa_line.json` + WAV clips), writes 16 kHz mono
PCM-16 WAV files, and emits clip-disjoint stratified `train.jsonl` and
`avqa_heldout.jsonl` (2,000 held-out clips with `random.Random(0)`).

Uses `scipy` + Python stdlib `wave` (with optional `soundfile` if installed) so
it runs natively on Trellis TPU/CPU containers without extra audio dependencies.

Usage:
  hf download --repo-type dataset Joysw909/AVQA --local-dir /root/datasets/avqa
  python -m tunix.dist_rl.examples.vlm_rl.tasks.prepare_avqa /root/datasets
"""

from __future__ import annotations

import argparse
import collections
import io
import json
from math import gcd
from pathlib import Path
import random
import string
import wave

import numpy as np
from scipy import signal as scipy_signal

SAMPLE_RATE = 16000
INSTRUCTION = (
    "Listen to the audio and answer the question. "
    "Answer with the letter of the correct option."
)
HELDOUT_SIZE = 2000


def build_prompt(
    audio_path: str, question: str, choices: list[str]
) -> list[dict]:
  """Builds the GPQA-style audio chat prompt matching Miles AVQA."""
  options = "\n".join(
      f"({letter}) {choice}"
      for letter, choice in zip(
          string.ascii_uppercase[: len(choices)], choices, strict=True
      )
  )
  return [
      {
          "role": "user",
          "content": [
              {"type": "audio", "audio": audio_path},
              {
                  "type": "text",
                  "text": f"{INSTRUCTION}\n\n{question}\n{options}",
              },
          ],
      }
  ]


def _read_audio_samples(source: str | Path | bytes) -> tuple[np.ndarray, int]:
  """Decodes a WAV/audio source into `(mono_float32, sample_rate)`."""
  try:
    import soundfile as sf  # pylint: disable=g-import-not-at-top

    data, sr = sf.read(
        io.BytesIO(source) if isinstance(source, bytes) else str(source),
        dtype="float32",
        always_2d=True,
    )
    return data.mean(axis=1).astype(np.float32), int(sr)
  except ImportError:
    pass

  fh = io.BytesIO(source) if isinstance(source, bytes) else open(source, "rb")
  try:
    with wave.open(fh, "rb") as wf:
      channels = wf.getnchannels()
      sampwidth = wf.getsampwidth()
      sr = wf.getframerate()
      raw = wf.readframes(wf.getnframes())
  finally:
    if not isinstance(source, bytes):
      fh.close()

  if sampwidth == 2:
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
  elif sampwidth == 4:
    pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
  elif sampwidth == 1:
    pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
  else:
    raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes.")
  if channels > 1:
    pcm = pcm.reshape(-1, channels).mean(axis=1)
  return pcm.astype(np.float32), int(sr)


def write_wav_16khz_mono(
    source: str | Path | bytes,
    path: Path,
    *,
    target_sr: int = SAMPLE_RATE,
) -> None:
  """Decodes `source`, resamples to `target_sr` mono, and writes PCM-16 WAV."""
  mono, sr = _read_audio_samples(source)
  if sr != target_sr and mono.size > 0:
    g = gcd(sr, target_sr)
    mono = scipy_signal.resample_poly(
        mono, up=target_sr // g, down=sr // g
    ).astype(np.float32)
  clipped = np.clip(mono, -1.0, 1.0)
  pcm16 = np.round(clipped * 32767.0).astype("<i2")
  path.parent.mkdir(parents=True, exist_ok=True)
  with wave.open(str(path), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(target_sr)
    wf.writeframes(pcm16.tobytes())


def prepare_avqa_dataset(
    root: str | Path,
    *,
    heldout_size: int = HELDOUT_SIZE,
    seed: int = 0,
    target_sr: int = SAMPLE_RATE,
) -> tuple[Path, Path, int, int]:
  """Converts `root/avqa` into `root/avqa_audio/{train,avqa_heldout}.jsonl`."""
  root_path = Path(root).resolve()
  out_dir = root_path / "avqa_audio"
  wav_dir = out_dir / "avqa_wav"
  wav_dir.mkdir(parents=True, exist_ok=True)

  manifest_path = root_path / "avqa" / "train_r1aqa_line.json"
  if not manifest_path.is_file():
    raise FileNotFoundError(
        f"Expected AVQA manifest at {manifest_path}. Download Joysw909/AVQA"
        f" into {root_path / 'avqa'} first."
    )

  by_clip: dict[Path, list[tuple[str, dict]]] = collections.defaultdict(list)
  with manifest_path.open(encoding="utf-8") as fh:
    for line in fh:
      line = line.strip()
      if not line:
        continue
      item = json.loads(line)
      rel = Path(item["audio_path"])
      source = root_path / "avqa" / rel.parent.name / rel.name
      if not source.is_file():
        continue
      audio_path = wav_dir / source.name
      if not audio_path.is_file():
        write_wav_16khz_mono(source, audio_path, target_sr=target_sr)
      choices = list(item["multi_choice"])
      letter = string.ascii_uppercase[int(item["answer"])]
      by_clip[audio_path].append((
          str(item["question_type"]),
          {
              "prompt": build_prompt(
                  str(audio_path.absolute()),
                  str(item["question_text"]),
                  choices,
              ),
              "label": letter,
              "metadata": {
                  "choices": choices,
                  "correct_letter": letter,
                  "question_type": str(item["question_type"]),
              },
          },
      ))

  # Clip-disjoint stratified holdout by the clip's first question_type.
  by_type: dict[str, list[list[dict]]] = collections.defaultdict(list)
  for questions in by_clip.values():
    by_type[questions[0][0]].append([row for _, row in questions])

  total_clips = sum(len(clips) for clips in by_type.values())
  if total_clips == 0:
    raise ValueError(f"No AVQA audio clips found under {root_path / 'avqa'}.")

  rng = random.Random(seed)
  train_rows: list[dict] = []
  heldout_rows: list[dict] = []
  for clips in by_type.values():
    rng.shuffle(clips)
    cut = min(len(clips), round(heldout_size * len(clips) / total_clips))
    heldout_rows.extend(row for clip in clips[:cut] for row in clip)
    train_rows.extend(row for clip in clips[cut:] for row in clip)
  rng.shuffle(train_rows)

  train_path = out_dir / "train.jsonl"
  heldout_path = out_dir / "avqa_heldout.jsonl"
  for path, rows in ((train_path, train_rows), (heldout_path, heldout_rows)):
    with path.open("w", encoding="utf-8") as fh:
      for row in rows:
        fh.write(json.dumps(row) + "\n")
    print(f"{path}: {len(rows)} rows")

  return train_path, heldout_path, len(train_rows), len(heldout_rows)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Prepare AVQA 16 kHz mono WAV + train/heldout JSONL."
  )
  parser.add_argument("root", type=str, help="Dataset root containing avqa/.")
  parser.add_argument(
      "--heldout-size",
      type=int,
      default=HELDOUT_SIZE,
      help="Number of held-out audio clips (default: 2000).",
  )
  parser.add_argument(
      "--seed", type=int, default=0, help="Stratified split seed (default: 0)."
  )
  args = parser.parse_args()
  prepare_avqa_dataset(
      args.root, heldout_size=args.heldout_size, seed=args.seed
  )


if __name__ == "__main__":
  main()
