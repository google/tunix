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

"""Deprecated alias of `tunix.rl.rollout.trajectory_collect_engine`.

`TrajectoryCollectEngine` lives in `tunix.rl.rollout.trajectory_collect_engine`.
This name is kept so that existing
`tunix.rl.agentic.trajectory.trajectory_collect_engine` imports keep working.
New code should import `tunix.rl.rollout.trajectory_collect_engine`.
"""

# TODO(noghabi): Remove this alias once code outside Tunix imports
# `tunix.rl.rollout.trajectory_collect_engine` directly.

import sys

from tunix.rl.rollout import trajectory_collect_engine as _trajectory_collect_engine
from tunix.rl.rollout.trajectory_collect_engine import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _trajectory_collect_engine
