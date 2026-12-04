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

"""Subcommand registry for Trajectory Explorer."""

from tunix.dist_rl.trajectory.explorer.commands import base
from tunix.dist_rl.trajectory.explorer.commands import find
from tunix.dist_rl.trajectory.explorer.commands import ping
from tunix.dist_rl.trajectory.explorer.commands import show
from tunix.dist_rl.trajectory.explorer.commands import summary

COMMAND_REGISTRY: dict[str, type[base.BaseCommand]] = {
    "ping": ping.PingCommand,
    "summary": summary.SummaryCommand,
    "show": show.ShowCommand,
    "find": find.FindCommand,
}
