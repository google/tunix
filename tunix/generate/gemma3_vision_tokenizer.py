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

"""Tokenizes Gemma 3 image placeholders for the native Gemma 3 model."""

from tunix.generate import tokenizer_adapter

IMAGE_SOFT_TOKEN = "<image_soft_token>"


def _unk_id(tokenizer) -> int | None:
  if hasattr(tokenizer, "unk_token_id") and tokenizer.unk_token_id is not None:
    return int(tokenizer.unk_token_id)
  if hasattr(tokenizer, "unk_id") and callable(tokenizer.unk_id):
    return int(tokenizer.unk_id())
  return None


class Gemma3VisionTokenizer(tokenizer_adapter.TokenizerAdapter):
  """Maps `<image_soft_token>` to the native Gemma 3 soft token placeholder ID.

  Works with both Hugging Face Gemma 3 tokenizers (which register
  `<image_soft_token>` as a single added token, e.g. ID 262144) and native
  Gemma 3 SentencePiece tokenizers (where ID 219 is `<img>` and
  `<image_soft_token>` is not a single piece).
  """

  def __init__(self, tokenizer, *, soft_token_id: int):
    super().__init__(tokenizer)
    self._soft_token_id = int(soft_token_id)
    self._source_id: int | None = None
    self._split_mode: bool = False

    if self._tokenizer_type == tokenizer_adapter.TokenizerType.SP:
      # SentencePiece Gemma 3 tokenizer stores the soft token at ID 219 (`<img>`)
      # rather than a single `<image_soft_token>` piece.
      if not 0 <= self._soft_token_id < self._tokenizer.vocab_size():
        raise ValueError(
            f"soft_token_id={self._soft_token_id} out of range for SP vocab."
        )
      self._split_mode = True
      return

    try:
      marker = super().encode(IMAGE_SOFT_TOKEN, add_special_tokens=False)
      double_marker = super().encode(
          IMAGE_SOFT_TOKEN * 2, add_special_tokens=False
      )
    except TypeError:
      marker = super().encode(IMAGE_SOFT_TOKEN)
      double_marker = super().encode(IMAGE_SOFT_TOKEN * 2)

    unk = _unk_id(tokenizer)
    if (
        len(marker) == 1
        and (unk is None or marker[0] != unk)
        and double_marker == marker * 2
    ):
      self._source_id = marker[0]
    else:
      raise ValueError("The tokenizer does not preserve Gemma 3 image markers.")

  def _encode_base(self, text: str, **kwargs) -> list[int]:
    if self._tokenizer_type == tokenizer_adapter.TokenizerType.SP:
      # SentencePieceProcessor.EncodeAsIds does not accept HF kwargs such as
      # `add_special_tokens`.
      sp_kwargs = {
          k: v for k, v in kwargs.items() if k != "add_special_tokens"
      }
      return super().encode(text, **sp_kwargs)
    return super().encode(text, **kwargs)

  def encode(self, text: str, **kwargs) -> list[int]:
    if self._split_mode:
      if IMAGE_SOFT_TOKEN not in text:
        return self._encode_base(text, **kwargs)
      parts = text.split(IMAGE_SOFT_TOKEN)
      tokens: list[int] = []
      for idx, part in enumerate(parts):
        if idx > 0:
          tokens.append(self._soft_token_id)
        if part:
          tokens.extend(self._encode_base(part, **kwargs))
      return tokens
    return [
        self._soft_token_id if token == self._source_id else token
        for token in self._encode_base(text, **kwargs)
    ]
