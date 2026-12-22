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

"""Unit tests for PingCommand execution."""

import contextlib
import io
import json
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import termcolor
from tunix.trajectory.explorer.commands import ping
from tunix.trajectory.explorer.commands import testing


class _Terminal(io.StringIO):
  """An in-memory stdout that reports to be a terminal."""

  def isatty(self) -> bool:
    return True


class PingTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.cmd = ping.PingCommand()

  @parameterized.named_parameters(
      ("empty_store", False, 0),
      ("prefilled_store", True, 2),
  )
  def test_execute_human_readable(
      self, prefill: bool, expected_count: int
  ) -> None:
    mem_store = testing.create_store(prefill=prefill)
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=False
    )
    self.assertEqual(exit_code, 0)
    self.assertEqual(
        out,
        "Trajectory Explorer initialized successfully."
        f" ({expected_count} trajectories accessible)\n",
    )

  def test_execute_json_output(self) -> None:
    mem_store = testing.create_store(prefill=True)
    exit_code, out = testing.execute_command(
        self.cmd, mem_store, output_json=True
    )
    self.assertEqual(exit_code, 0)
    data = json.loads(out)
    self.assertEqual(data, {"status": "ok", "trajectories_count": 2})

  def test_output_that_is_not_a_terminal_has_no_color_codes(self) -> None:
    # `execute_command` captures stdout, as a pipe or a file would.
    with mock.patch.object(termcolor, "colored", autospec=True) as mock_colored:
      exit_code, out = testing.execute_command(
          self.cmd, testing.create_store(prefill=True)
      )
    self.assertEqual(exit_code, 0)
    mock_colored.assert_not_called()
    self.assertEqual(
        out,
        "Trajectory Explorer initialized successfully."
        " (2 trajectories accessible)\n",
    )

  def test_terminal_output_is_colored(self) -> None:
    terminal = _Terminal()
    with (
        contextlib.redirect_stdout(terminal),
        mock.patch.object(
            termcolor,
            "colored",
            autospec=True,
            side_effect=lambda text, color: f"<{color}>{text}</{color}>",
        ),
    ):
      exit_code = self.cmd.execute(testing.create_store(prefill=True))
    self.assertEqual(exit_code, 0)
    self.assertEqual(
        terminal.getvalue(),
        "<green>Trajectory Explorer initialized successfully."
        " (2 trajectories accessible)</green>\n",
    )


if __name__ == "__main__":
  absltest.main()
