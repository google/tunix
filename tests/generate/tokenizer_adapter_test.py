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

from absl.testing import absltest
from unittest import mock
import transformers
from tunix.generate import tokenizer_adapter as adapter


AutoTokenizer = transformers.AutoTokenizer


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

  def _adapter_echoing_messages(self) -> adapter.TokenizerAdapter:
    tokenizer = mock.Mock()
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: messages
    return adapter.TokenizerAdapter(tokenizer)

  def test_chat_template_keeps_list_content_as_parts(self):
    image = {'type': 'image', 'url': 'x.png'}
    messages = [{
        'role': 'user',
        'content': [{'type': 'text', 'text': 'hi <eos>there'}, image],
    }]

    out = self._adapter_echoing_messages().apply_chat_template(messages)

    self.assertEqual(
        out[0]['content'], [{'type': 'text', 'text': 'hi there'}, image]
    )

  def test_chat_template_accepts_a_message_without_content(self):
    messages = [
        {'role': 'assistant', 'tool_calls': [{'id': '1'}]},
        {'role': 'user', 'content': 'a<bos>b'},
    ]

    out = self._adapter_echoing_messages().apply_chat_template(messages)

    self.assertEqual(out[0], {'role': 'assistant', 'tool_calls': [{'id': '1'}]})
    self.assertEqual(out[1]['content'], 'ab')


class TokenizerTest(absltest.TestCase):

  def test_default_tokenizer(self):
    tokenizer = adapter.Tokenizer()
    self.assertEqual(tokenizer.tokenizer_type, 'sentencepiece')
    self.assertIsNotNone(tokenizer._tokenizer_type, adapter.TokenizerType.SP)


if __name__ == '__main__':
  absltest.main()
