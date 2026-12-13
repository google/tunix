# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#

import copy
import pickle
from typing import Any

from absl.testing import absltest
from unittest import mock
import transformers
from tunix.generate import tokenizer_adapter as adapter


AutoTokenizer = transformers.AutoTokenizer


class _FakeTokenizer:
  """A picklable tokenizer with the methods the adapter requires."""

  bos_token: str = '<bos>'

  def encode(self, text: str, **kwargs: Any) -> list[int]:
    return [1, 2, 3]

  def decode(self, ids: list[int], **kwargs: Any) -> str:
    return 'decoded'

  def bos_id(self) -> int:
    return 11

  def eos_id(self) -> int:
    return 12

  def pad_id(self) -> int:
    return 0


class TokenizerAdapterTest(absltest.TestCase):

  def test_forwards_wrapped_tokenizer_attributes(self):
    tokenizer = mock.Mock()
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.decode.return_value = 'decoded'
    tokenizer.bos_id.return_value = 11
    tokenizer.eos_id.return_value = 12
    tokenizer.pad_id.return_value = 0
    tokenizer.bos_token = '<bos>'
    tokenizer.eos_token = '<eos>'

    tokenizer_adapter = adapter.TokenizerAdapter(tokenizer)

    self.assertEqual(tokenizer_adapter.bos_token, '<bos>')
    self.assertEqual(tokenizer_adapter.eos_token, '<eos>')

  def test_adapter_can_be_deep_copied(self):
    tokenizer_adapter = adapter.TokenizerAdapter(_FakeTokenizer())

    copied = copy.deepcopy(tokenizer_adapter)

    self.assertIsInstance(copied, adapter.TokenizerAdapter)
    self.assertIsNot(copied.tokenizer, tokenizer_adapter.tokenizer)
    self.assertEqual(copied.bos_token, '<bos>')

  def test_adapter_can_be_pickled(self):
    tokenizer_adapter = adapter.TokenizerAdapter(_FakeTokenizer())

    restored = pickle.loads(pickle.dumps(tokenizer_adapter))

    self.assertIsInstance(restored, adapter.TokenizerAdapter)
    self.assertEqual(restored.bos_id(), 11)
    self.assertEqual(restored.encode('x'), [1, 2, 3])

  def test_hf_tokenizer_adapter(self):
    # Additional assignment to handle google internal logics.
    model = None  # pylint: disable=unused-variable
    #
    if model is None:
      model = 'meta-llama/Meta-Llama-3-8B-Instruct'
    hf_tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer_adapter = adapter.TokenizerAdapter(hf_tokenizer)
    self.assertEqual(
        tokenizer_adapter._tokenizer_type, adapter.TokenizerType.HF
    )
    self.assertIsNotNone(tokenizer_adapter.bos_id())
    self.assertIsNotNone(tokenizer_adapter.eos_id())
    self.assertIsNotNone(tokenizer_adapter.pad_id())
    encoded = tokenizer_adapter.encode('test', add_special_tokens=False)
    self.assertIsNotNone(encoded)
    decoded = tokenizer_adapter.decode(encoded)
    self.assertIsNotNone(decoded)
    self.assertEqual(decoded, 'test')


class TokenizerTest(absltest.TestCase):

  def test_default_tokenizer(self):
    tokenizer = adapter.Tokenizer()
    self.assertEqual(tokenizer.tokenizer_type, 'sentencepiece')
    self.assertIsNotNone(tokenizer._tokenizer_type, adapter.TokenizerType.SP)


if __name__ == '__main__':
  absltest.main()
