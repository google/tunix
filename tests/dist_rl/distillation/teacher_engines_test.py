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

"""Tests for the OPD HTTP teacher engine registry."""

from absl.testing import absltest
from tunix.dist_rl.distillation import teacher_engines
from tunix.dist_rl.distillation import vllm_teacher


class TeacherEnginesTest(absltest.TestCase):

  def test_supported_engines_and_lookup(self):
    self.assertEqual(teacher_engines.SUPPORTED_TEACHER_ENGINES, ("vllm",))
    self.assertIs(teacher_engines.get_codec("vllm"), vllm_teacher.VLLM_CODEC)

  def test_rejects_unknown_engine(self):
    with self.assertRaisesRegex(ValueError, "Unsupported teacher engine"):
      teacher_engines.get_codec("unknown")


if __name__ == "__main__":
  absltest.main()
