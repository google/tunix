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

"""Tokenizes HF Gemma 3 image placeholders for the native Gemma 3 model."""

from tunix.generate import tokenizer_adapter

IMAGE_SOFT_TOKEN = "<image_soft_token>"


class Gemma3VisionTokenizer(tokenizer_adapter.TokenizerAdapter):
  """Translates the HF vision-only ID to the model's reserved soft token ID."""

  def __init__(self, tokenizer, *, soft_token_id: int):
    super().__init__(tokenizer)
    marker = super().encode(IMAGE_SOFT_TOKEN, add_special_tokens=False)
    if (
        len(marker) != 1
        or marker[0] == tokenizer.unk_token_id
        or super().encode(IMAGE_SOFT_TOKEN * 2, add_special_tokens=False)
        != marker * 2
    ):
      raise ValueError("The tokenizer does not preserve Gemma 3 image markers.")
    self._source_id = marker[0]
    self._soft_token_id = soft_token_id

  def encode(self, text: str, **kwargs) -> list[int]:
    return [
        self._soft_token_id if token == self._source_id else token
        for token in super().encode(text, **kwargs)
    ]
