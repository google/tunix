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
"""Unit tests for GSM8K reward functions."""

from absl.testing import absltest
from absl.testing import parameterized
from tunix.cli.reward_fn import gsm8k


class Gsm8kRewardFnTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="positive_int",
          completion="<reasoning>ok</reasoning><answer>42</answer>",
          answer="42",
          expected=1.5,
      ),
      dict(
          testcase_name="decimal",
          completion="<answer>3.14</answer>",
          answer="3.14",
          expected=1.5,
      ),
      dict(
          testcase_name="leading_decimal",
          completion="<answer>.5</answer>",
          answer="0.5",
          expected=1.5,
      ),
      dict(
          testcase_name="comma_separated_int",
          completion="<answer>1,000</answer>",
          answer="1,000",
          expected=1.5,
      ),
      dict(
          testcase_name="comma_separated_float_with_currency",
          completion="<answer>$1,234,567.89</answer>",
          answer="1234567.89",
          expected=1.5,
      ),
      dict(
          testcase_name="negative_int",
          completion="<answer>-5</answer>",
          answer="-5",
          expected=1.5,
      ),
      dict(
          testcase_name="negative_comma_decimal",
          completion="<answer>-1,234.5</answer>",
          answer="-1234.5",
          expected=1.5,
      ),
      dict(
          testcase_name="negative_leading_decimal",
          completion="<answer>-.5</answer>",
          answer="-0.5",
          expected=1.5,
      ),
      dict(
          testcase_name="period_before_number",
          completion="<answer>Approx. 42</answer>",
          answer="42",
          expected=1.5,
      ),
      dict(
          testcase_name="trailing_sentence_period",
          completion="<answer>The answer is 1,000.</answer>",
          answer="1000",
          expected=1.5,
      ),
      dict(
          testcase_name="wrong_number",
          completion="<answer>41</answer>",
          answer="42",
          expected=0.0,
      ),
      dict(
          testcase_name="missing_answer_tag",
          completion="42",
          answer="42",
          expected=0,
      ),
      dict(
          testcase_name="no_number_in_answer",
          completion="<answer>no number</answer>",
          answer="42",
          expected=0,
      ),
      dict(
          testcase_name="number_after_answer_end_tag",
          completion="<answer>none</answer> 42",
          answer="42",
          expected=0,
      ),
  )
  def test_check_numbers(
      self, completion: str, answer: str, expected: float
  ) -> None:
    scores = gsm8k.check_numbers(
        prompts=["q"], completions=[completion], answer=[answer]
    )
    self.assertEqual(scores, [expected])


if __name__ == "__main__":
  absltest.main()
